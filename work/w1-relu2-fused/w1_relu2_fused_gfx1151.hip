// Fused W1 (up_proj) + tanh-clamped squared-ReLU + active/force bitmask kernels
// for gfx1151 (RDNA 3.5, wave32). Zero FP64, zero private scratch, zero LDS.
//
// Task decomposition (fused and unfused W1):
//   grid  = (ceil_div(NG, 4), U, 1), block = 128 threads = 4 waves.
//   NG = N/32 = 75 neuron groups; G = K/32 = 48 MXFP4 blocks along K.
//   Wave task (z = blockIdx.y, ng = blockIdx.x*4 + wave):
//     * lane l owns output neuron j = ng*32 + l (one ballot group);
//     * loops b = 0..G-1 ascending; per block loads one 16 B uint4 (32
//       sequential E2M1 nibbles of neuron j) and one UE8M0 scale byte; a
//       wave32 issues 32 * 16 B = 512 contiguous bytes per nibble load and
//       32 contiguous scale bytes per scale load, software-prefetched one
//       block ahead;
//     * each decoded weight is shared across every active token of the route
//       entry (M = 1..4); x is loaded as 4-float 16 B broadcast chunks and is
//       reused by all lanes;
//     * strict k-ascending FMA chain matches the unfused kernel and host
//       reference bit for bit;
//     * epilogue applies w1_relu2_f32, writes mid[row_t*N + j], and (fused)
//       emits active_mask / force_mask via wave32 __ballot_sync.
//
// Fast nibble decode: each lane seeds a register table entry for nibble
// lane&15 (canonical E2M1 float bits, exact for 1..252 scales), then the hot
// loop uses a warp shuffle lookup + strict multiply by the power-of-two scale.
// If any lane in a wave has a special scale (0 or 253..255) the whole wave
// takes the exact w1_weight_bits slow path for that block.
//
// Unfused baseline = w1_relu2_unfused_kernel (writes mid) followed by
// w1_bitmask_build_kernel (one wave per route entry, reads mid from DRAM/L2,
// emits active_mask/force_mask). Fused saves that entire second kernel and its
// mid read; zero extra DRAM pass.
//
// Mock host/device syntax check (no hipcc/GPU):
//   clang++ -x c++ -std=c++20 -fsyntax-only -D__HIPCC__ -Imock_hip -I. \
//     -Wall -Wextra -Wpedantic -Wshadow -Werror w1_relu2_fused_gfx1151.hip
//   clang++ -x c++ -std=c++20 -fsyntax-only -D__HIPCC__ -D__HIP_DEVICE_COMPILE__ \
//     -D__AMDGCN_WAVEFRONT_SIZE__=32 -Imock_hip -I. -Wall -Wextra -Wpedantic \
//     -Wshadow -Werror w1_relu2_fused_gfx1151.hip
// Cross-build on dev build host (never on a compute node):
//   hipcc -O3 -DNDEBUG -std=c++20 -Wall -Wextra -Werror -ffp-contract=off \
//     -fno-fast-math -fno-gpu-flush-denormals-to-zero \
//     -Xclang -fdenormal-fp-math-f32=ieee -mno-wavefrontsize64 \
//     --offload-arch=gfx1151 -I. -c w1_relu2_fused_gfx1151.hip -o w1.o

#include <hip/hip_runtime.h>

#include "w1_relu2_fused_spec.hpp"

namespace w1fused {

#if defined(__HIP_DEVICE_COMPILE__)
#if defined(__AMDGCN_WAVEFRONT_SIZE__) && (__AMDGCN_WAVEFRONT_SIZE__ != 32)
#error "w1_relu2_fused_gfx1151 requires wave32 (gfx1151 / -mno-wavefrontsize64)"
#endif
static_assert(kLanes == 32u && kTileWaves == 4u, "wave32 4-wave block layout");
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

__device__ __forceinline__ uint32_t wave32_ballot(bool pred) {
    return static_cast<uint32_t>(__ballot_sync(0xFFFFFFFFull, pred ? 1 : 0));
}

__device__ __forceinline__ uint32_t wave32_shfl_u32(uint32_t v, uint32_t src) {
    const int r = __shfl(__builtin_bit_cast(int, v), static_cast<int>(src), 32);
    return __builtin_bit_cast(uint32_t, r);
}

// 16 B aligned vector load (weights and 4-float x chunks). Emits
// global_load_b128 on gfx1151.
__device__ __forceinline__ uint4 w1_load_u4(const void* p) {
    uint4 v;
    const void* a = __builtin_assume_aligned(p, 16);
    __builtin_memcpy(&v, a, sizeof(v));
    return v;
}

struct W1XP {
    const float* p0;
    const float* p1;
    const float* p2;
    const float* p3;
};

struct W1MP {
    float* p0;
    float* p1;
    float* p2;
    float* p3;
};

template <uint32_t CT>
struct W1Acc {
    float v[CT];
};

__device__ __forceinline__ void w1_load_x4(const float* p, float (&out)[4]) {
    const uint4 u = w1_load_u4(p);
    out[0] = bits_to_f32(u.x);
    out[1] = bits_to_f32(u.y);
    out[2] = bits_to_f32(u.z);
    out[3] = bits_to_f32(u.w);
}

template <uint32_t CT>
__device__ __forceinline__ void w1_apply_nibble_fast(
    uint32_t nib, float scl, const float (&x0)[4], const float (&x1)[4],
    const float (&x2)[4], const float (&x3)[4], uint32_t jj, W1Acc<CT>& acc,
    uint32_t lut_bits) {
    const uint32_t ebits = wave32_shfl_u32(lut_bits, nib);
    const float wv = w1_mul(bits_to_f32(ebits), scl);
    if constexpr (CT >= 1u) acc.v[0] = w1_fma(wv, x0[jj], acc.v[0]);
    if constexpr (CT >= 2u) acc.v[1] = w1_fma(wv, x1[jj], acc.v[1]);
    if constexpr (CT >= 3u) acc.v[2] = w1_fma(wv, x2[jj], acc.v[2]);
    if constexpr (CT >= 4u) acc.v[3] = w1_fma(wv, x3[jj], acc.v[3]);
}

template <uint32_t CT>
__device__ __forceinline__ void w1_block_fast(
    uint32_t b, uint4 w, uint32_t sc, const W1XP& xp, W1Acc<CT>& acc,
    uint32_t lut_bits) {
    const float scl = bits_to_f32(sc << 23u);  // sc in 1..252
    const uint32_t block_k = b << 5u;
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll 1
#endif
    for (uint32_t half = 0u; half < 8u; ++half) {
        const uint32_t kbase = block_k + (half << 2u);
        const uint32_t wi = half >> 1u;
        const uint32_t word = (wi == 0u)   ? w.x
                              : (wi == 1u) ? w.y
                              : (wi == 2u) ? w.z
                                           : w.w;
        const uint32_t hshift = (half & 1u) << 4u;
        float x0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float x1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float x2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float x3[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        w1_load_x4(xp.p0 + kbase, x0);
        if constexpr (CT >= 2u) w1_load_x4(xp.p1 + kbase, x1);
        if constexpr (CT >= 3u) w1_load_x4(xp.p2 + kbase, x2);
        if constexpr (CT >= 4u) w1_load_x4(xp.p3 + kbase, x3);
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
        for (uint32_t jj = 0u; jj < 4u; ++jj) {
            const uint32_t nib = (word >> (hshift + (jj << 2u))) & 0xFu;
            w1_apply_nibble_fast<CT>(nib, scl, x0, x1, x2, x3, jj, acc, lut_bits);
        }
    }
}

template <uint32_t CT>
__device__ __forceinline__ void w1_block_slow(
    uint32_t b, uint4 w, uint32_t sc, const W1XP& xp, W1Acc<CT>& acc,
    uint32_t& local_err) {
    const uint32_t block_k = b << 5u;
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll 1
#endif
    for (uint32_t half = 0u; half < 8u; ++half) {
        const uint32_t kbase = block_k + (half << 2u);
        const uint32_t wi = half >> 1u;
        const uint32_t word = (wi == 0u)   ? w.x
                              : (wi == 1u) ? w.y
                              : (wi == 2u) ? w.z
                                           : w.w;
        const uint32_t hshift = (half & 1u) << 4u;
        float x0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float x1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float x2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float x3[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        w1_load_x4(xp.p0 + kbase, x0);
        if constexpr (CT >= 2u) w1_load_x4(xp.p1 + kbase, x1);
        if constexpr (CT >= 3u) w1_load_x4(xp.p2 + kbase, x2);
        if constexpr (CT >= 4u) w1_load_x4(xp.p3 + kbase, x3);
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
        for (uint32_t jj = 0u; jj < 4u; ++jj) {
            const uint32_t nib = (word >> (hshift + (jj << 2u))) & 0xFu;
            const uint32_t wb = w1_weight_bits(nib, sc, local_err);
            const float wv = bits_to_f32(wb);
            if constexpr (CT >= 1u) acc.v[0] = w1_fma(wv, x0[jj], acc.v[0]);
            if constexpr (CT >= 2u) acc.v[1] = w1_fma(wv, x1[jj], acc.v[1]);
            if constexpr (CT >= 3u) acc.v[2] = w1_fma(wv, x2[jj], acc.v[2]);
            if constexpr (CT >= 4u) acc.v[3] = w1_fma(wv, x3[jj], acc.v[3]);
        }
    }
}

template <uint32_t CT, bool kFused>
__device__ __forceinline__ uint32_t w1_run_task(
    uint32_t z, uint32_t ng, uint32_t lane, const uint8_t* nib_group,
    const uint8_t* sc_group, const uint32_t* force_e, const float* x,
    const uint32_t* tok, const uint32_t* rows, float* mid, uint32_t* active_mask,
    uint32_t* force_mask, uint32_t N, uint32_t K, uint32_t G, uint32_t NG) {
    W1XP xp;
    xp.p0 = x + size_t(tok[0]) * size_t(K);
    xp.p1 = (CT >= 2u) ? (x + size_t(tok[1]) * size_t(K)) : xp.p0;
    xp.p2 = (CT >= 3u) ? (x + size_t(tok[2]) * size_t(K)) : xp.p0;
    xp.p3 = (CT >= 4u) ? (x + size_t(tok[3]) * size_t(K)) : xp.p0;
    W1MP mp;
    mp.p0 = mid + size_t(rows[0]) * size_t(N);
    mp.p1 = (CT >= 2u) ? (mid + size_t(rows[1]) * size_t(N)) : mp.p0;
    mp.p2 = (CT >= 3u) ? (mid + size_t(rows[2]) * size_t(N)) : mp.p0;
    mp.p3 = (CT >= 4u) ? (mid + size_t(rows[3]) * size_t(N)) : mp.p0;

    uint32_t local_err = kErrNone;
    // Exact non-finite input scan over all K values of the active tokens.
    for (uint32_t k = lane; k < K; k += kLanes) {
        if constexpr (CT >= 1u) {
            if ((f32_to_bits(xp.p0[k]) & 0x7F800000u) == 0x7F800000u)
                local_err |= kErrNonFiniteInput;
        }
        if constexpr (CT >= 2u) {
            if ((f32_to_bits(xp.p1[k]) & 0x7F800000u) == 0x7F800000u)
                local_err |= kErrNonFiniteInput;
        }
        if constexpr (CT >= 3u) {
            if ((f32_to_bits(xp.p2[k]) & 0x7F800000u) == 0x7F800000u)
                local_err |= kErrNonFiniteInput;
        }
        if constexpr (CT >= 4u) {
            if ((f32_to_bits(xp.p3[k]) & 0x7F800000u) == 0x7F800000u)
                local_err |= kErrNonFiniteInput;
        }
    }

    // Per-wave nibble table: lane l holds canonical E2M1 bits of nibble l&15.
    const uint32_t lut_bits = w1_decode_e2m1_bits(lane & 15u);

    W1Acc<CT> acc;
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
    for (uint32_t t = 0u; t < CT; ++t) acc.v[t] = 0.0f;

    const size_t lane_off = size_t(lane) * 16u;
    uint4 cur_w = w1_load_u4(nib_group + lane_off);
    uint32_t cur_sc = uint32_t(sc_group[lane]);
    for (uint32_t b = 0u; b < G; ++b) {
        uint4 next_w = cur_w;
        uint32_t next_sc = cur_sc;
        if (b + 1u < G) {
            next_w = w1_load_u4(nib_group + size_t(b + 1u) * 512u + lane_off);
            next_sc = uint32_t(sc_group[size_t(b + 1u) * 32u + lane]);
        }
        if (!__any(w1_scale_bad(cur_sc) ? 1 : 0)) {
            w1_block_fast<CT>(b, cur_w, cur_sc, xp, acc, lut_bits);
        } else {
            w1_block_slow<CT>(b, cur_w, cur_sc, xp, acc, local_err);
        }
        cur_w = next_w;
        cur_sc = next_sc;
    }

    const uint32_t neuron = (ng << 5u) + lane;
    uint32_t act_flag = 0u;
    uint32_t force_flag = 0u;
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
    for (uint32_t t = 0u; t < CT; ++t) {
        const float y = acc.v[t];
        const float a = w1_relu2_f32(y);
        if (!is_finite_f32(y) || !is_finite_f32(a))
            local_err |= kErrNonFiniteCompute;
        float* dst = (t == 0u) ? mp.p0 : (t == 1u) ? mp.p1 : (t == 2u) ? mp.p2 : mp.p3;
        dst[neuron] = a;
        if (a != 0.0f) act_flag = 1u;
        const uint32_t ab = f32_to_bits(a);
        if (!is_finite_f32(a) || ab == 0x80000000u) force_flag = 1u;
    }
    if constexpr (kFused) {
        const uint32_t act_word = wave32_ballot(act_flag != 0u);
        const uint32_t force_word =
            wave32_ballot(force_flag != 0u) | force_e[ng];
        if (lane == 0u) {
            active_mask[size_t(z) * size_t(NG) + size_t(ng)] = act_word;
            force_mask[size_t(z) * size_t(NG) + size_t(ng)] = force_word;
        }
    }
    return local_err;
}

template <bool kFused>
__device__ __forceinline__ void w1_kernel_impl(
    const float* __restrict__ x, const uint8_t* __restrict__ nibbles,
    const uint8_t* __restrict__ scales, const uint32_t* __restrict__ force_static,
    const CompactRouteTable* __restrict__ route, float* __restrict__ mid,
    uint32_t* __restrict__ active_mask, uint32_t* __restrict__ force_mask,
    uint32_t* __restrict__ err_flag, uint32_t M, uint32_t N, uint32_t K,
    uint32_t top_k, uint32_t num_experts, uint32_t U) {
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;

    bool bad_launch = false;
    if constexpr (kFused) {
        bad_launch = w1_fused_bad_launch(
            x, nibbles, scales, force_static, route, mid, active_mask, force_mask,
            err_flag, blockDim.x, blockDim.y, blockDim.z, gridDim.x, gridDim.y,
            gridDim.z, U, N);
    } else {
        bad_launch = w1_unfused_bad_launch(
            x, nibbles, scales, route, mid, err_flag, blockDim.x, blockDim.y,
            blockDim.z, gridDim.x, gridDim.y, gridDim.z, U, N);
    }
    const uint32_t dim_err = w1_dim_error(M, N, K, top_k, num_experts, U);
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

    const uint32_t NG = N >> 5u;
    const uint32_t G = K >> 5u;
    const uint32_t z = blockIdx.y;
    if (z >= U) return;
    const uint32_t ng = blockIdx.x * kTileWaves + wave;
    if (ng >= NG) return;

    const CompactRouteEntry entry = route->entries[z];
    const uint32_t ent_err = route_entry_error(entry, M, top_k, num_experts);
    if (ent_err != kErrNone) {
        if (ng == 0u && lane == 0u) flag_error_dev(err_flag, ent_err);
        return;
    }
    if (entry.expert_id == kNoExpert) return;

    uint32_t C;
    uint32_t tok[4];
    uint32_t rows[4];
    entry_active_tokens_rows(entry, top_k, C, tok, rows);
    const uint32_t eid = uint32_t(entry.expert_id);
    const uint8_t* nib_group =
        nibbles + size_t(eid) * size_t(w1_nibble_bytes(N, K)) +
        w1_nibble_group_offset(K, ng);
    const uint8_t* sc_group =
        scales + size_t(eid) * size_t(w1_scale_bytes(N, K)) +
        w1_scale_group_offset(K, ng);
    const uint32_t* force_e = nullptr;
    if constexpr (kFused) force_e = force_static + size_t(eid) * size_t(NG);

    uint32_t local_err = kErrNone;
    switch (C) {
        case 1u:
            local_err = w1_run_task<1u, kFused>(
                z, ng, lane, nib_group, sc_group, force_e, x, tok, rows, mid,
                active_mask, force_mask, N, K, G, NG);
            break;
        case 2u:
            local_err = w1_run_task<2u, kFused>(
                z, ng, lane, nib_group, sc_group, force_e, x, tok, rows, mid,
                active_mask, force_mask, N, K, G, NG);
            break;
        case 3u:
            local_err = w1_run_task<3u, kFused>(
                z, ng, lane, nib_group, sc_group, force_e, x, tok, rows, mid,
                active_mask, force_mask, N, K, G, NG);
            break;
        case 4u:
            local_err = w1_run_task<4u, kFused>(
                z, ng, lane, nib_group, sc_group, force_e, x, tok, rows, mid,
                active_mask, force_mask, N, K, G, NG);
            break;
        default:
            local_err |= kErrRouteTable;
            break;
    }
    if (__any(local_err != kErrNone ? 1 : 0)) {
        const uint32_t werr = wave32_or_reduce(local_err);
        if (lane == 0u) flag_error_dev(err_flag, werr);
    }
}

__launch_bounds__(kTileThreads)
__global__ void w1_relu2_fused_kernel(
    const float* __restrict__ x, const uint8_t* __restrict__ nibbles,
    const uint8_t* __restrict__ scales, const uint32_t* __restrict__ force_static,
    const CompactRouteTable* __restrict__ route, float* __restrict__ mid,
    uint32_t* __restrict__ active_mask, uint32_t* __restrict__ force_mask,
    uint32_t* __restrict__ err_flag, uint32_t M, uint32_t N, uint32_t K,
    uint32_t top_k, uint32_t num_experts, uint32_t U) {
    w1_kernel_impl<true>(x, nibbles, scales, force_static, route, mid, active_mask,
                         force_mask, err_flag, M, N, K, top_k, num_experts, U);
}

__launch_bounds__(kTileThreads)
__global__ void w1_relu2_unfused_kernel(
    const float* __restrict__ x, const uint8_t* __restrict__ nibbles,
    const uint8_t* __restrict__ scales, const CompactRouteTable* __restrict__ route,
    float* __restrict__ mid, uint32_t* __restrict__ err_flag, uint32_t M, uint32_t N,
    uint32_t K, uint32_t top_k, uint32_t num_experts, uint32_t U) {
    w1_kernel_impl<false>(x, nibbles, scales, nullptr, route, mid, nullptr, nullptr,
                          err_flag, M, N, K, top_k, num_experts, U);
}

// ---------------------------------------------------------------------------
// Standalone bitmask builder (unfused baseline second kernel).
// Matches relu2_w2_v2's standalone bitmask_build: one wave per route entry,
// one ballot per 32-neuron group; also emits the separate active/force masks.
// ---------------------------------------------------------------------------
template <uint32_t C>
__device__ __forceinline__ void w1_build_masks_body(
    const float* __restrict__ mid, const uint32_t* __restrict__ force_e,
    const uint32_t* rows, uint32_t lane, uint32_t K, uint32_t G,
    uint32_t* __restrict__ active_z, uint32_t* __restrict__ force_z) {
    const float* m0 = mid + size_t(rows[0]) * size_t(K);
    const float* m1 = (C >= 2u) ? (mid + size_t(rows[1]) * size_t(K)) : m0;
    const float* m2 = (C >= 3u) ? (mid + size_t(rows[2]) * size_t(K)) : m0;
    const float* m3 = (C >= 4u) ? (mid + size_t(rows[3]) * size_t(K)) : m0;
    (void)m1;
    (void)m2;
    (void)m3;
    for (uint32_t g = 0u; g < G; ++g) {
        const uint32_t k = (g << 5u) + lane;
        uint32_t act = 0u;
        uint32_t force = 0u;
        const float v0 = m0[k];
        if (v0 != 0.0f) act = 1u;
        if (!is_finite_f32(v0) || f32_to_bits(v0) == 0x80000000u) force = 1u;
        if constexpr (C >= 2u) {
            const float v1 = m1[k];
            if (v1 != 0.0f) act = 1u;
            if (!is_finite_f32(v1) || f32_to_bits(v1) == 0x80000000u) force = 1u;
        }
        if constexpr (C >= 3u) {
            const float v2 = m2[k];
            if (v2 != 0.0f) act = 1u;
            if (!is_finite_f32(v2) || f32_to_bits(v2) == 0x80000000u) force = 1u;
        }
        if constexpr (C >= 4u) {
            const float v3 = m3[k];
            if (v3 != 0.0f) act = 1u;
            if (!is_finite_f32(v3) || f32_to_bits(v3) == 0x80000000u) force = 1u;
        }
        const uint32_t aw = wave32_ballot(act != 0u);
        const uint32_t fw = wave32_ballot(force != 0u) | force_e[g];
        if (lane == 0u) {
            active_z[g] = aw;
            force_z[g] = fw;
        }
    }
}

__launch_bounds__(kTileThreads)
__global__ void w1_bitmask_build_kernel(
    const float* __restrict__ mid, const uint32_t* __restrict__ force_static,
    const CompactRouteTable* __restrict__ route, uint32_t* __restrict__ active_mask,
    uint32_t* __restrict__ force_mask, uint32_t* __restrict__ err_flag, uint32_t U,
    uint32_t M, uint32_t Kmid, uint32_t top_k, uint32_t num_experts) {
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const bool bad_launch = w1_bitmask_build_bad_launch(
        mid, force_static, route, active_mask, force_mask, err_flag, blockDim.x,
        blockDim.y, blockDim.z, gridDim.x, gridDim.y, gridDim.z, U, Kmid);
    uint32_t dim_err = compact_dim_error(M, top_k, num_experts);
    if (Kmid == 0u || Kmid > kMaxNeurons || (Kmid % kMxfp4Block) != 0u ||
        U == 0u || U > kMaxCompactEntries)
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
    const uint32_t z = blockIdx.x * kTileWaves + wave;
    if (z >= U) return;
    const CompactRouteEntry entry = route->entries[z];
    const uint32_t ent_err = route_entry_error(entry, M, top_k, num_experts);
    if (ent_err != kErrNone) {
        if (lane == 0u) flag_error_dev(err_flag, ent_err);
        return;
    }
    if (entry.expert_id == kNoExpert) return;
    uint32_t C;
    uint32_t tok[4];
    uint32_t rows[4];
    entry_active_tokens_rows(entry, top_k, C, tok, rows);
    const uint32_t G = Kmid >> 5u;
    const uint32_t eid = uint32_t(entry.expert_id);
    const uint32_t* force_e = force_static + size_t(eid) * size_t(G);
    uint32_t* active_z = active_mask + size_t(z) * size_t(G);
    uint32_t* force_z = force_mask + size_t(z) * size_t(G);
    switch (C) {
        case 1u:
            w1_build_masks_body<1u>(mid, force_e, rows, lane, Kmid, G, active_z,
                                    force_z);
            break;
        case 2u:
            w1_build_masks_body<2u>(mid, force_e, rows, lane, Kmid, G, active_z,
                                    force_z);
            break;
        case 3u:
            w1_build_masks_body<3u>(mid, force_e, rows, lane, Kmid, G, active_z,
                                    force_z);
            break;
        case 4u:
            w1_build_masks_body<4u>(mid, force_e, rows, lane, Kmid, G, active_z,
                                    force_z);
            break;
        default:
            if (lane == 0u) flag_error_dev(err_flag, kErrRouteTable);
            break;
    }
}

// ---------------------------------------------------------------------------
// Host launch helpers.
// ---------------------------------------------------------------------------
inline hipError_t w1_launch_fused(
    const float* x, const uint8_t* nibbles, const uint8_t* scales,
    const uint32_t* force_static, const CompactRouteTable* route, float* mid,
    uint32_t* active_mask, uint32_t* force_mask, uint32_t* err_flag, uint32_t U,
    uint32_t M, uint32_t N, uint32_t K, uint32_t top_k, uint32_t num_experts,
    hipStream_t stream = nullptr) {
    if (U == 0u) return hipSuccess;
    const uint32_t ng = N / kMxfp4Block;
    const uint32_t gx = ceil_div_u32(ng, kTileWaves);
    const dim3 grid(gx == 0u ? 1u : gx, U == 0u ? 1u : U, 1u);
    hipLaunchKernelGGL(w1_relu2_fused_kernel, grid, dim3(kTileThreads, 1u, 1u), 0,
                       stream, x, nibbles, scales, force_static, route, mid,
                       active_mask, force_mask, err_flag, M, N, K, top_k,
                       num_experts, U);
    return hipGetLastError();
}

inline hipError_t w1_launch_unfused(
    const float* x, const uint8_t* nibbles, const uint8_t* scales,
    const CompactRouteTable* route, float* mid, uint32_t* err_flag, uint32_t U,
    uint32_t M, uint32_t N, uint32_t K, uint32_t top_k, uint32_t num_experts,
    hipStream_t stream = nullptr) {
    if (U == 0u) return hipSuccess;
    const uint32_t ng = N / kMxfp4Block;
    const uint32_t gx = ceil_div_u32(ng, kTileWaves);
    const dim3 grid(gx == 0u ? 1u : gx, U == 0u ? 1u : U, 1u);
    hipLaunchKernelGGL(w1_relu2_unfused_kernel, grid, dim3(kTileThreads, 1u, 1u), 0,
                       stream, x, nibbles, scales, route, mid, err_flag, M, N, K,
                       top_k, num_experts, U);
    return hipGetLastError();
}

inline hipError_t w1_launch_bitmask_build(
    const float* mid, const uint32_t* force_static, const CompactRouteTable* route,
    uint32_t* active_mask, uint32_t* force_mask, uint32_t* err_flag, uint32_t U,
    uint32_t M, uint32_t Kmid, uint32_t top_k, uint32_t num_experts,
    hipStream_t stream = nullptr) {
    if (U == 0u) return hipSuccess;
    const uint32_t gx = ceil_div_u32(U, kTileWaves);
    const dim3 grid(gx == 0u ? 1u : gx, 1u, 1u);
    hipLaunchKernelGGL(w1_bitmask_build_kernel, grid, dim3(kTileThreads, 1u, 1u), 0,
                       stream, mid, force_static, route, active_mask, force_mask,
                       err_flag, U, M, Kmid, top_k, num_experts);
    return hipGetLastError();
}

}  // namespace w1fused
