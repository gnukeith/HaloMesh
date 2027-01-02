// LD-DEC12 v3 cold-cache AB/BA parity and timing benchmark for the fused W1 +
// relu2 + bitmask kernel on gfx1151 (RDNA 3.5, wave32).
//
// Arms (AB/BA alternating per rep; 64 MiB MALL/L2 flush + sync before EVERY
// timed launch):
//   Arm A (v2): embedded LD-DEC12 v2 fused kernel (pure branchless VALU E2M1
//               integer decode, no LDS table) - baseline silicon winner.
//   Arm B (v3): w1_relu2_fused_v3_kernel (256-entry byte-pair LDS E2M1 LUT).
//   Unfused:    w1_relu2_unfused_v3_kernel + w1_bitmask_build_v3_kernel.
//
// Sweeps M=4,U=36 and M=1,U=10 across s in {0.0, 0.70, 0.85, 0.90} on the
// verified Flash W1 TP-3 shard geometry (N=2400, K=1536, G=48, NG=75).
// Each s point uses deterministic positive latent x and per-neuron sign
// controlled MXFP4 weights so exactly round(s*N) output neurons per expert
// activate to +0.0f and the rest stay strictly positive.
//
// Parity gate (full geometry, every sweep point and special phase):
//   * CPU reference vs v2 fused, v3 fused, and v3 unfused+builder on mid,
//     active_mask, force_mask and d_err, bit for bit;
//   * v2 fused vs v3 fused bit-for-bit equality and v3 unfused vs v3 fused
//     bit-for-bit equality (mid/active/force/err);
//   * (active_mask | force_mask) equals the exact relu2_w2_v2 standalone
//     bitmask_build mask word bit for bit;
//   * dedicated special phase with scales {0, 253, 254, 255}, nibbles 0/8,
//     x in {+0, -0, subnormal, finite, qNaN, sNaN, +Inf, -Inf};
//   * every parity arm runs after poison_parity_outputs() (0xFF) so a silent
//     no-op or partial write cannot pass on stale output bytes.
//
// Peak explicit GPU + host allocation is compile-time bounded under 200 MiB
// including a --flush-mb 128 flush buffer.
//
// Cross-build on dev build host (never on a compute node):
//   hipcc -O3 -DNDEBUG -std=c++20 -Wall -Wextra -Werror -ffp-contract=off \
//     -fno-fast-math -fno-gpu-flush-denormals-to-zero \
//     -Xclang -fdenormal-fp-math-f32=ieee -mno-wavefrontsize64 \
//     --offload-arch=gfx1151 -I. -o w1_relu2_fused_v3_bench \
//     w1_relu2_fused_v3_bench.hip -lamdhip64
// Mock host/device syntax check (no hipcc/GPU):
//   clang++ -x c++ -std=c++20 -fsyntax-only -D__HIPCC__ -Imock_hip -I. \
//     -Wall -Wextra -Wpedantic -Wshadow -Werror w1_relu2_fused_v3_bench.hip
//   clang++ -x c++ -std=c++20 -fsyntax-only -D__HIPCC__ -D__HIP_DEVICE_COMPILE__ \
//     -D__AMDGCN_WAVEFRONT_SIZE__=32 -Imock_hip -I. -Wall -Wextra -Wpedantic \
//     -Wshadow -Werror w1_relu2_fused_v3_bench.hip

#include <hip/hip_runtime.h>

#include "w1_relu2_fused_v3_gfx1151.hip"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

using namespace w1fused_v3;

namespace {

constexpr uint32_t kN = kFlashW1Neurons;        // 2400
constexpr uint32_t kK = kFlashW1Latent;         // 1536
constexpr uint32_t kNG = kFlashW1NeuronGroups;  // 75
constexpr uint32_t kG = kFlashW1Groups;         // 48
constexpr uint32_t kArena = kFlashArenaExperts; // 36
constexpr uint32_t kTopKUsed = 10u;
constexpr uint32_t kMaxRows = kMaxWindowTokens * kTopK;  // 40
constexpr uint32_t kMaxU = kMaxCompactEntries;           // 40
constexpr uint32_t kMaxFlushMb = 128u;
constexpr uint32_t kMaxReps = 4096u;

// Explicit allocation budget (bytes). Worst case is --flush-mb 128.
constexpr size_t kGpuNibbles = size_t(kArena) * kFlashW1NibbleBytes;
constexpr size_t kGpuScales = size_t(kArena) * kFlashW1ScaleBytes;
constexpr size_t kGpuX = size_t(kMaxWindowTokens) * kK * 4u;
constexpr size_t kGpuMid = size_t(kMaxRows) * kN * 4u;
constexpr size_t kGpuForceStatic = size_t(kArena) * kNG * 4u;
constexpr size_t kGpuMask = size_t(kMaxU) * kNG * 4u;
constexpr size_t kGpuSmall = sizeof(CompactRouteTable) + 16u;
constexpr size_t kGpuFlushMax = size_t(kMaxFlushMb) * 1024u * 1024u;
constexpr size_t kGpuTotalMax = kGpuNibbles + kGpuScales + kGpuX + kGpuMid +
                                kGpuForceStatic + 2u * kGpuMask + kGpuSmall +
                                kGpuFlushMax;
// Host live bound (exact worst case): one packed expert buffer, 4 mid vectors
// (oracle, read, v2 snapshot, unfused snapshot), 9 mask vectors (oracle,
// read, v2, unfused x active/force + W2 reference), static force upload copy,
// x, two route table copies, ids vector (kMaxRows ints), and three timing
// vectors at --reps 4096.
constexpr size_t kHostBound =
    size_t(kFlashW1ExpertBytes) + 4u * kGpuMid + 9u * kGpuMask +
    kGpuForceStatic + kGpuX + 2u * sizeof(CompactRouteTable) +
    size_t(kMaxRows) * sizeof(int32_t) +
    3u * size_t(kMaxReps) * sizeof(float) + 64u;
constexpr size_t kMiB = 1024u * 1024u;
static_assert(kGpuTotalMax + kHostBound < 200u * kMiB,
              "peak explicit GPU + host allocation must be < 200 MiB");

// ---------------------------------------------------------------------------
// Embedded LD-DEC12 v2 fused baseline kernel (Arm A). Same task decomposition,
// dense grid, pure branchless VALU E2M1 decode, one-block-ahead prefetch,
// scalar x loads, strict ascending-k FMA chain, ballot masks and error bits as
// the v2 silicon winner; only namespace/prefix names differ.
// ---------------------------------------------------------------------------
namespace v2base {

using namespace w1fused_v3;

__device__ __forceinline__ void v2_load_u4(const void* p, uint4& v) {
    const void* a = __builtin_assume_aligned(p, 16);
    __builtin_memcpy(&v, a, sizeof(v));
}

template <uint32_t CT>
__device__ __forceinline__ void v2_chunk_valu(
    uint32_t word, uint32_t hshift, uint32_t kbase, const W1XP& xp, float scl,
    W1Acc<CT>& acc) {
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
        const float wv = w1_mul(w1_e2m1_valu_f32(nib), scl);
        if constexpr (CT >= 1u) acc.v[0] = w1_fma(wv, x0[jj], acc.v[0]);
        if constexpr (CT >= 2u) acc.v[1] = w1_fma(wv, x1[jj], acc.v[1]);
        if constexpr (CT >= 3u) acc.v[2] = w1_fma(wv, x2[jj], acc.v[2]);
        if constexpr (CT >= 4u) acc.v[3] = w1_fma(wv, x3[jj], acc.v[3]);
    }
}

template <uint32_t CT>
__device__ __forceinline__ void v2_block_valu(
    uint32_t b, uint4 w, uint32_t sc, const W1XP& xp, W1Acc<CT>& acc) {
    const float scl = bits_to_f32(sc << 23u);
    const uint32_t block_k = b << 5u;
    if constexpr (CT == 1u) {
        v2_chunk_valu<CT>(w.x, 0u, block_k + 0u, xp, scl, acc);
        v2_chunk_valu<CT>(w.x, 16u, block_k + 4u, xp, scl, acc);
        v2_chunk_valu<CT>(w.y, 0u, block_k + 8u, xp, scl, acc);
        v2_chunk_valu<CT>(w.y, 16u, block_k + 12u, xp, scl, acc);
        v2_chunk_valu<CT>(w.z, 0u, block_k + 16u, xp, scl, acc);
        v2_chunk_valu<CT>(w.z, 16u, block_k + 20u, xp, scl, acc);
        v2_chunk_valu<CT>(w.w, 0u, block_k + 24u, xp, scl, acc);
        v2_chunk_valu<CT>(w.w, 16u, block_k + 28u, xp, scl, acc);
    } else {
        uint4 rot = w;
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll 1
#endif
        for (uint32_t wi = 0u; wi < 4u; ++wi) {
            const uint32_t word = rot.x;
            rot.x = rot.y;
            rot.y = rot.z;
            rot.z = rot.w;
            v2_chunk_valu<CT>(word, 0u, block_k + (wi << 3u), xp, scl, acc);
            v2_chunk_valu<CT>(word, 16u, block_k + (wi << 3u) + 4u, xp, scl, acc);
        }
    }
}

template <uint32_t CT>
__device__ __forceinline__ void v2_block_slow(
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

template <uint32_t CT>
__device__ __forceinline__ uint32_t v2_run_task(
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

    W1Acc<CT> acc;
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
    for (uint32_t t = 0u; t < CT; ++t) acc.v[t] = 0.0f;

    const size_t lane_off = size_t(lane) * 16u;
    uint4 cur_w;
    v2_load_u4(nib_group + lane_off, cur_w);
    uint32_t cur_sc = uint32_t(sc_group[lane]);
    for (uint32_t b = 0u; b < G; ++b) {
        uint4 next_w = cur_w;
        uint32_t next_sc = cur_sc;
        if (b + 1u < G) {
            v2_load_u4(nib_group + size_t(b + 1u) * 512u + lane_off, next_w);
            next_sc = uint32_t(sc_group[size_t(b + 1u) * 32u + lane]);
        }
        if (!__any(w1_scale_bad(cur_sc) ? 1 : 0)) {
            v2_block_valu<CT>(b, cur_w, cur_sc, xp, acc);
        } else {
            v2_block_slow<CT>(b, cur_w, cur_sc, xp, acc, local_err);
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
    const uint32_t act_word = wave32_ballot(act_flag != 0u);
    const uint32_t force_word = wave32_ballot(force_flag != 0u) | force_e[ng];
    if (lane == 0u) {
        active_mask[size_t(z) * size_t(NG) + size_t(ng)] = act_word;
        force_mask[size_t(z) * size_t(NG) + size_t(ng)] = force_word;
    }
    return local_err;
}

__launch_bounds__(kTileThreads)
__global__ void v2_fused_baseline_kernel(
    const float* __restrict__ x, const uint8_t* __restrict__ nibbles,
    const uint8_t* __restrict__ scales, const uint32_t* __restrict__ force_static,
    const CompactRouteTable* __restrict__ route, float* __restrict__ mid,
    uint32_t* __restrict__ active_mask, uint32_t* __restrict__ force_mask,
    uint32_t* __restrict__ err_flag, uint32_t M, uint32_t N, uint32_t K,
    uint32_t top_k, uint32_t num_experts, uint32_t U) {
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;

    const bool bad_launch = w1_fused_bad_launch(
        x, nibbles, scales, force_static, route, mid, active_mask, force_mask,
        err_flag, blockDim.x, blockDim.y, blockDim.z, gridDim.x, gridDim.y,
        gridDim.z, U, N);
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
    const uint32_t total = U * NG;
    const uint32_t task = blockIdx.x * kTileWaves + wave;
    if (task >= total) return;
    const uint32_t z_raw = task / NG;
    const uint32_t ng_raw = task - z_raw * NG;
    const uint32_t z = wave_uniform_u32(z_raw);
    const uint32_t ng = wave_uniform_u32(ng_raw);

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
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
    for (uint32_t t = 0u; t < 4u; ++t) {
        tok[t] = wave_uniform_u32(tok[t]);
        rows[t] = wave_uniform_u32(rows[t]);
    }
    const uint32_t eid = uint32_t(wave_uniform_u32(entry.expert_id));
    const uint8_t* nib_group =
        nibbles + size_t(eid) * size_t(w1_nibble_bytes(N, K)) +
        w1_nibble_group_offset(K, ng);
    const uint8_t* sc_group =
        scales + size_t(eid) * size_t(w1_scale_bytes(N, K)) +
        w1_scale_group_offset(K, ng);
    const uint32_t* force_e = force_static + size_t(eid) * size_t(NG);

    uint32_t local_err = kErrNone;
    switch (C) {
        case 1u:
            local_err = v2_run_task<1u>(z, ng, lane, nib_group, sc_group, force_e,
                                        x, tok, rows, mid, active_mask,
                                        force_mask, N, K, G, NG);
            break;
        case 2u:
            local_err = v2_run_task<2u>(z, ng, lane, nib_group, sc_group, force_e,
                                        x, tok, rows, mid, active_mask,
                                        force_mask, N, K, G, NG);
            break;
        case 3u:
            local_err = v2_run_task<3u>(z, ng, lane, nib_group, sc_group, force_e,
                                        x, tok, rows, mid, active_mask,
                                        force_mask, N, K, G, NG);
            break;
        case 4u:
            local_err = v2_run_task<4u>(z, ng, lane, nib_group, sc_group, force_e,
                                        x, tok, rows, mid, active_mask,
                                        force_mask, N, K, G, NG);
            break;
        default:
            local_err |= kErrRouteTable;
            break;
    }
    if (__any(local_err != kErrNone ? 1 : 0)) {
        const uint32_t werr = wave32_or_reduce_err(local_err);
        if (lane == 0u) flag_error_dev(err_flag, werr);
    }
}

inline hipError_t launch_fused(
    const float* x, const uint8_t* nibbles, const uint8_t* scales,
    const uint32_t* force_static, const CompactRouteTable* route, float* mid,
    uint32_t* active_mask, uint32_t* force_mask, uint32_t* err_flag, uint32_t U,
    uint32_t M, uint32_t N, uint32_t K, uint32_t top_k, uint32_t num_experts,
    hipStream_t stream = nullptr) {
    if (U == 0u) return hipSuccess;
    const uint32_t ng = N / kMxfp4Block;
    const uint32_t gx = ceil_div_u32(U * ng, kTileWaves);
    const dim3 grid(gx == 0u ? 1u : gx, 1u, 1u);
    hipLaunchKernelGGL(v2_fused_baseline_kernel, grid,
                       dim3(kTileThreads, 1u, 1u), 0, stream, x, nibbles, scales,
                       force_static, route, mid, active_mask, force_mask,
                       err_flag, M, N, K, top_k, num_experts, U);
    return hipGetLastError();
}

}  // namespace v2base

__global__ void w1_flush_kernel(uint32_t* __restrict__ buf, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    uint32_t acc = 0u;
    for (; i < n; i += stride) {
        acc += buf[i];
        buf[i] = acc;
    }
    if (acc == 0xDEADBEEFu) buf[0] = acc;
}

uint64_t sm64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

uint32_t gcd_u32(uint32_t a, uint32_t b) {
    while (b != 0u) {
        const uint32_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

bool bench_hip_ok(hipError_t e, const char* what) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "BENCH_HIP_ERROR %s code=%d\n", what, int(e));
        return false;
    }
    return true;
}

double median_of(std::vector<float>& v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    if (n == 0u) return 0.0;
    if ((n & 1u) != 0u) return double(v[n / 2u]);
    return 0.5 * (double(v[n / 2u - 1u]) + double(v[n / 2u]));
}

double mean_of(const std::vector<float>& v) {
    if (v.empty()) return 0.0;
    double s = 0.0;
    for (float x : v) s += double(x);
    return s / double(v.size());
}

// Diff sums carry 0xFFFFFFFFu as a mismatch sentinel; saturate so it cannot
// wrap modulo 2^32 back to 0 (PASS).
uint32_t sat_add_u32(uint32_t a, uint32_t b) {
    if (a == 0xFFFFFFFFu || b == 0xFFFFFFFFu) return 0xFFFFFFFFu;
    const uint32_t s = a + b;
    return s < a ? 0xFFFFFFFFu : s;
}

struct Args {
    uint32_t reps = 10u;
    uint32_t warmup = 2u;
    uint32_t flush_mb = 64u;
};

void print_usage(const char* argv0) {
    std::printf(
        "usage: %s [--reps N] [--warmup N] [--flush-mb N] [--help]\n"
        "  --reps N      timed AB/BA repetitions per point (default 10, 1..%u)\n"
        "  --warmup N    warmup launches per arm per point (default 2, 0..%u)\n"
        "  --flush-mb N  MALL/L2 flush buffer MiB (default 64, 0..%u)\n",
        argv0, kMaxReps, kMaxReps, kMaxFlushMb);
}

Args parse_args(int argc, char** argv) {
    Args a{};
    for (int i = 1; i < argc; ++i) {
        const char* arg = argv[i];
        if (std::strcmp(arg, "--help") == 0 || std::strcmp(arg, "-h") == 0) {
            print_usage(argv[0]);
            std::exit(0);
        }
        if (i + 1 >= argc) {
            std::fprintf(stderr, "BENCH_ARG_MISSING %s\n", arg);
            print_usage(argv[0]);
            std::exit(2);
        }
        const char* val = argv[++i];
        char* end = nullptr;
        const long v = std::strtol(val, &end, 10);
        if (end == nullptr || end == val || *end != '\0' || v < 0 ||
            v > long(kMaxReps)) {
            std::fprintf(stderr, "BENCH_ARG_BAD %s=%s\n", arg, val);
            std::exit(2);
        }
        if (std::strcmp(arg, "--reps") == 0) {
            if (v < 1 || v > long(kMaxReps)) {
                std::fprintf(stderr, "BENCH_ARG_BAD %s=%s (1..%u)\n", arg, val,
                             kMaxReps);
                std::exit(2);
            }
            a.reps = uint32_t(v);
        } else if (std::strcmp(arg, "--warmup") == 0) {
            if (v > long(kMaxReps)) {
                std::fprintf(stderr, "BENCH_ARG_BAD %s=%s (0..%u)\n", arg, val,
                             kMaxReps);
                std::exit(2);
            }
            a.warmup = uint32_t(v);
        } else if (std::strcmp(arg, "--flush-mb") == 0) {
            if (v < 0 || v > long(kMaxFlushMb)) {
                std::fprintf(stderr, "BENCH_ARG_BAD %s=%s (0..%u)\n", arg, val,
                             kMaxFlushMb);
                std::exit(2);
            }
            a.flush_mb = uint32_t(v);
        } else {
            std::fprintf(stderr, "BENCH_ARG_UNKNOWN %s\n", arg);
            std::exit(2);
        }
    }
    return a;
}

struct DeviceBuffers {
    uint8_t* nibbles = nullptr;
    uint8_t* scales = nullptr;
    float* x = nullptr;
    CompactRouteTable* route = nullptr;
    float* mid = nullptr;
    uint32_t* force_static = nullptr;
    uint32_t* active_mask = nullptr;
    uint32_t* force_mask = nullptr;
    uint32_t* err = nullptr;
    uint32_t* flush = nullptr;
    uint32_t flush_u32 = 0u;

    DeviceBuffers() = default;
    DeviceBuffers(const DeviceBuffers&) = delete;
    DeviceBuffers& operator=(const DeviceBuffers&) = delete;
    ~DeviceBuffers() { release(); }

    bool alloc(uint32_t flush_mb) {
        flush_u32 = uint32_t((size_t(flush_mb) * kMiB) / 4u);
        const bool ok =
            bench_hip_ok(hipMalloc(reinterpret_cast<void**>(&nibbles), kGpuNibbles),
                         "malloc_nibbles") &&
            bench_hip_ok(hipMalloc(reinterpret_cast<void**>(&scales), kGpuScales),
                         "malloc_scales") &&
            bench_hip_ok(hipMalloc(reinterpret_cast<void**>(&x), kGpuX),
                         "malloc_x") &&
            bench_hip_ok(hipMalloc(reinterpret_cast<void**>(&route),
                                   sizeof(CompactRouteTable)),
                         "malloc_route") &&
            bench_hip_ok(hipMalloc(reinterpret_cast<void**>(&mid), kGpuMid),
                         "malloc_mid") &&
            bench_hip_ok(hipMalloc(reinterpret_cast<void**>(&force_static),
                                   kGpuForceStatic),
                         "malloc_force_static") &&
            bench_hip_ok(hipMalloc(reinterpret_cast<void**>(&active_mask), kGpuMask),
                         "malloc_active_mask") &&
            bench_hip_ok(hipMalloc(reinterpret_cast<void**>(&force_mask), kGpuMask),
                         "malloc_force_mask") &&
            bench_hip_ok(hipMalloc(reinterpret_cast<void**>(&err), 4u), "malloc_err");
        if (!ok) return false;
        if (flush_u32 > 0u) {
            if (!bench_hip_ok(
                    hipMalloc(reinterpret_cast<void**>(&flush),
                              size_t(flush_u32) * 4u),
                    "malloc_flush"))
                return false;
        }
        return true;
    }

    void release() {
        (void)hipFree(nibbles);
        (void)hipFree(scales);
        (void)hipFree(x);
        (void)hipFree(route);
        (void)hipFree(mid);
        (void)hipFree(force_static);
        (void)hipFree(active_mask);
        (void)hipFree(force_mask);
        (void)hipFree(err);
        (void)hipFree(flush);
        nibbles = nullptr;
        scales = nullptr;
        x = nullptr;
        route = nullptr;
        mid = nullptr;
        force_static = nullptr;
        active_mask = nullptr;
        force_mask = nullptr;
        err = nullptr;
        flush = nullptr;
    }
};

struct EventPair {
    hipEvent_t start = nullptr;
    hipEvent_t stop = nullptr;
    ~EventPair() {
        if (start != nullptr) (void)hipEventDestroy(start);
        if (stop != nullptr) (void)hipEventDestroy(stop);
    }
    bool create() {
        return bench_hip_ok(hipEventCreate(&start), "event_create_start") &&
               bench_hip_ok(hipEventCreate(&stop), "event_create_stop");
    }
};

struct HostBuffers {
    std::vector<uint8_t> packed_nibbles;
    std::vector<uint8_t> packed_scales;
    std::vector<float> x;
    std::vector<float> oracle_mid;
    std::vector<float> read_mid;
    std::vector<uint32_t> oracle_active;
    std::vector<uint32_t> oracle_force;
    std::vector<float> v2_mid;
    std::vector<uint32_t> v2_active;
    std::vector<uint32_t> v2_force;
    std::vector<float> unfused_mid;
    std::vector<uint32_t> unfused_active;
    std::vector<uint32_t> unfused_force;
    std::vector<uint32_t> read_active;
    std::vector<uint32_t> read_force;
    std::vector<uint32_t> w2_ref;
    std::vector<uint32_t> force_static;
    HostBuffers()
        : packed_nibbles(kFlashW1NibbleBytes),
          packed_scales(kFlashW1ScaleBytes),
          x(size_t(kMaxWindowTokens) * kK),
          oracle_mid(size_t(kMaxRows) * kN),
          read_mid(size_t(kMaxRows) * kN),
          oracle_active(size_t(kMaxU) * kNG),
          oracle_force(size_t(kMaxU) * kNG),
          v2_mid(size_t(kMaxRows) * kN),
          v2_active(size_t(kMaxU) * kNG),
          v2_force(size_t(kMaxU) * kNG),
          unfused_mid(size_t(kMaxRows) * kN),
          unfused_active(size_t(kMaxU) * kNG),
          unfused_force(size_t(kMaxU) * kNG),
          read_active(size_t(kMaxU) * kNG),
          read_force(size_t(kMaxU) * kNG),
          w2_ref(size_t(kMaxU) * kNG),
          force_static(size_t(kArena) * kNG) {}
};

// Poison every output/intermediate buffer with 0xFF before each parity arm so
// a silent no-op or partial write cannot pass on stale golden bytes from the
// previous arm. Strictly outside timed windows. err_flag is zeroed separately
// because the kernel only atomicOrs error bits into it on error.
void poison_parity_outputs(DeviceBuffers& d) {
    (void)hipMemset(d.mid, 0xFF, kGpuMid);
    (void)hipMemset(d.active_mask, 0xFF, kGpuMask);
    (void)hipMemset(d.force_mask, 0xFF, kGpuMask);
}

bool prepare_parity_arm(DeviceBuffers& db) {
    poison_parity_outputs(db);
    return bench_hip_ok(hipMemset(db.err, 0, 4u), "memset_err") &&
           bench_hip_ok(hipDeviceSynchronize(), "sync_poison");
}

// Deterministic route fixtures:
//   M=1, top_k=10 -> U=10 (experts 0..9, one token)
//   M=4, top_k=10 -> U=36 (32 entries C=1 + 4 entries C=2; 40 selections)
bool make_route(uint32_t M, uint32_t top_k, uint32_t& U_out,
                std::vector<int32_t>& ids) {
    ids.clear();
    ids.reserve(size_t(M) * size_t(top_k));
    if (M == 1u && top_k == 10u) {
        for (uint32_t sl = 0u; sl < 10u; ++sl) ids.push_back(int32_t(sl));
        U_out = 10u;
        return true;
    }
    if (M == 4u && top_k == 10u) {
        for (uint32_t sl = 0u; sl < 10u; ++sl) ids.push_back(int32_t(sl));
        for (uint32_t sl = 0u; sl < 10u; ++sl) ids.push_back(int32_t(10u + sl));
        for (uint32_t sl = 0u; sl < 10u; ++sl) ids.push_back(int32_t(20u + sl));
        for (uint32_t sl = 0u; sl < 6u; ++sl) ids.push_back(int32_t(30u + sl));
        for (uint32_t sl = 0u; sl < 4u; ++sl) ids.push_back(int32_t(sl));
        U_out = 36u;
        return true;
    }
    return false;
}

// Positive x in [0.001, 0.01675] so sign-controlled weights yield exact
// per-neuron activation zeros and moderate positive activations.
void make_x_sweep(HostBuffers& hb, uint32_t M, uint64_t seed) {
    for (uint32_t m = 0u; m < M; ++m) {
        for (uint32_t k = 0u; k < kK; ++k) {
            const uint32_t h = uint32_t(sm64(seed ^ (uint64_t(m) << 32) ^ k));
            hb.x[size_t(m) * kK + k] = 0.001f + float(h & 63u) * 0.00025f;
        }
    }
}

void make_x_special(HostBuffers& hb, uint32_t M, uint64_t seed) {
    auto finite_val = [&](uint32_t m, uint32_t k) {
        const uint32_t h = uint32_t(sm64(seed ^ (uint64_t(m) << 40) ^ k));
        const float mag = 0.125f + float(h & 63u) * 0.01f;
        return ((h >> 8) & 1u) != 0u ? mag : -mag;
    };
    for (uint32_t m = 0u; m < M; ++m)
        for (uint32_t k = 0u; k < kK; ++k)
            hb.x[size_t(m) * kK + k] = finite_val(m, k);
    // Token 0 stays finite: +0, -0, subnormal, finite mixed values.
    hb.x[0] = 0.0f;
    hb.x[1] = -0.0f;
    hb.x[2] = std::numeric_limits<float>::denorm_min();
    hb.x[3] = 1.0f;
    hb.x[4] = -1.0f;
    hb.x[5] = -0.25f;
    hb.x[6] = 2.0f;
    hb.x[7] = 0.5f;
    if (M >= 2u) {
        const size_t r = size_t(1u) * kK;
        hb.x[r + 0] = -0.0f;
        hb.x[r + 1] = 0.5f;
        hb.x[r + 2] = bits_to_f32(0x7FC00000u);
        hb.x[r + 3] = std::numeric_limits<float>::infinity();
        hb.x[r + 4] = -std::numeric_limits<float>::infinity();
        hb.x[r + 5] = bits_to_f32(0x7F800001u);
        hb.x[r + 6] = 1.0f;
    } else {
        // M=1: the only token carries the non-finite inputs.
        hb.x[0] = -0.0f;
        hb.x[1] = 0.5f;
        hb.x[2] = bits_to_f32(0x7FC00000u);
        hb.x[3] = std::numeric_limits<float>::infinity();
        hb.x[4] = -std::numeric_limits<float>::infinity();
        hb.x[5] = bits_to_f32(0x7F800001u);
        hb.x[6] = 1.0f;
    }
}

void set_tile_nibble(uint8_t* pn, uint32_t ng, uint32_t b, uint32_t lane, uint32_t j,
                     uint8_t nib) {
    const size_t off = (size_t(ng) * kG + b) * 512u + size_t(lane) * 16u;
    uint8_t* byte = pn + off + (j >> 1);
    const uint32_t shift = (j & 1u) * 4u;
    *byte = uint8_t((*byte & ~(uint8_t(0x0Fu) << shift)) | uint8_t((nib & 0x0Fu) << shift));
}

// Normal fixture: exact round(s*N) zero-activation neurons per expert.
// Special fixture: finite random nibbles, then injected special scales
// {0, 253, 254, 255} with overflow nibbles and canonical nibble 0/8.
void build_fixture_expert(uint8_t* pn, uint8_t* ps, uint32_t eid, double s,
                          uint64_t seed, bool special) {
    std::memset(pn, 0, kFlashW1NibbleBytes);
    std::memset(ps, 0, kFlashW1ScaleBytes);
    if (special) {
        for (uint32_t ng = 0u; ng < kNG; ++ng) {
            for (uint32_t b = 0u; b < kG; ++b) {
                for (uint32_t lane = 0u; lane < kLanes; ++lane) {
                    const size_t tile = size_t(ng) * kG + b;
                    const uint64_t h =
                        seed ^ (uint64_t(eid) << 32) ^ (tile * 32u + lane);
                    const uint64_t r = sm64(h);
                    for (uint32_t q = 0u; q < 16u; ++q)
                        pn[(tile * 32u + lane) * 16u + q] =
                            uint8_t(sm64(r + q) & 0xFFu);
                    ps[tile * 32u + lane] = uint8_t(120u + (sm64(r + 17u) % 6u));
                }
            }
        }
        const uint32_t n0 = 0u, n1 = 1u, n2 = 2u, n3 = 3u;
        const uint32_t n4 = 10u * 32u + 5u, n5 = 20u * 32u + 7u;
        auto set_scale = [&](uint32_t n, uint32_t b, uint8_t sc) {
            const uint32_t ng = n >> 5u, lane = n & 31u;
            ps[(size_t(ng) * kG + b) * 32u + lane] = sc;
        };
        set_scale(n0, 0u, 0u);
        set_scale(n1, 0u, 253u);
        set_scale(n2, 0u, 254u);
        set_scale(n3, 0u, 255u);
        set_scale(n4, 1u, 255u);
        set_scale(n5, 2u, 0u);
        for (uint32_t n = 1u; n <= 2u; ++n) {
            const uint32_t ng = n >> 5u, lane = n & 31u;
            set_tile_nibble(pn, ng, 0u, lane, 0u, 7u);
            set_tile_nibble(pn, ng, 0u, lane, 4u, 15u);
            set_tile_nibble(pn, ng, 0u, lane, 8u, 0u);
            set_tile_nibble(pn, ng, 0u, lane, 9u, 8u);
        }
        return;
    }
    const uint32_t zeros = uint32_t(std::llround(s * double(kN)));
    const uint32_t active_count = kN > zeros ? kN - zeros : 0u;
    uint32_t mult =
        (uint32_t(sm64(seed ^ (uint64_t(eid) * 0x9E3779B97F4A7C15ull)) & 0x7FFFFFFFull)) |
        1u;
    while (gcd_u32(mult, kN) != 1u) mult += 2u;
    const uint32_t offset =
        uint32_t(sm64(seed + uint64_t(eid) * 0x100000001ull + 7u) % uint64_t(kN));
    for (uint32_t ng = 0u; ng < kNG; ++ng) {
        for (uint32_t b = 0u; b < kG; ++b) {
            for (uint32_t lane = 0u; lane < kLanes; ++lane) {
                const uint32_t n = ng * kLanes + lane;
                const uint32_t rank =
                    uint32_t((uint64_t(n) * uint64_t(mult) + uint64_t(offset)) %
                             uint64_t(kN));
                const bool active = rank < active_count;
                const size_t tile = size_t(ng) * kG + b;
                const uint64_t h = sm64(seed ^ (uint64_t(eid) << 40) ^
                                        (uint64_t(tile) * 32u + lane));
                uint8_t* dst = pn + (tile * 32u + lane) * 16u;
                for (uint32_t q = 0u; q < 16u; ++q) dst[q] = 0u;
                for (uint32_t j = 0u; j < 32u; ++j) {
                    const uint8_t m = uint8_t(1u + (sm64(h + j) % 7ull));
                    const uint8_t nib = uint8_t((active ? 0u : 8u) | m);
                    dst[j >> 1] = uint8_t(dst[j >> 1] | uint8_t(nib << ((j & 1u) * 4u)));
                }
                ps[tile * 32u + lane] = uint8_t(116u + (sm64(h ^ 0x55ull) % 3u));
            }
        }
    }
}

uint32_t float_bits_diffs(const std::vector<float>& a, const std::vector<float>& b,
                          size_t n) {
    uint32_t d = 0u;
    for (size_t i = 0; i < n; ++i)
        if (f32_to_bits(a[i]) != f32_to_bits(b[i]))
            d = sat_add_u32(d, 1u);
    return d;
}

uint32_t u32_diffs(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b,
                   size_t n) {
    uint32_t d = 0u;
    for (size_t i = 0; i < n; ++i)
        if (a[i] != b[i]) d = sat_add_u32(d, 1u);
    return d;
}

uint32_t count_neg_zero(const std::vector<float>& a, size_t n) {
    uint32_t d = 0u;
    for (size_t i = 0; i < n; ++i)
        if (f32_to_bits(a[i]) == 0x80000000u) d = sat_add_u32(d, 1u);
    return d;
}

bool upload_expert_and_oracle(DeviceBuffers& db, HostBuffers& hb,
                              const CompactRouteTable& table, uint32_t U, uint32_t M,
                              uint32_t top_k, uint32_t eid, double s, uint64_t seed,
                              bool special, uint32_t& oracle_err, uint64_t& active_pop) {
    build_fixture_expert(hb.packed_nibbles.data(), hb.packed_scales.data(), eid, s,
                         seed, special);
    const size_t n_off = size_t(eid) * kFlashW1NibbleBytes;
    const size_t s_off = size_t(eid) * kFlashW1ScaleBytes;
    if (!bench_hip_ok(hipMemcpy(db.nibbles + n_off, hb.packed_nibbles.data(),
                                kFlashW1NibbleBytes, hipMemcpyHostToDevice),
                      "copy_nibbles") ||
        !bench_hip_ok(hipMemcpy(db.scales + s_off, hb.packed_scales.data(),
                                kFlashW1ScaleBytes, hipMemcpyHostToDevice),
                      "copy_scales"))
        return false;
    const uint32_t* force_e = hb.force_static.data() + size_t(eid) * kNG;
    bool found = false;
    for (uint32_t z = 0u; z < U; ++z) {
        const CompactRouteEntry& e = table.entries[z];
        if (e.expert_id != uint16_t(eid)) continue;
        found = true;
        oracle_err |= w1_entry_reference_host(
            hb.packed_nibbles.data(), hb.packed_scales.data(), force_e, hb.x.data(), e,
            M, kN, kK, top_k, kArena, hb.oracle_mid.data(),
            hb.oracle_active.data() + size_t(z) * kNG,
            hb.oracle_force.data() + size_t(z) * kNG);
        for (uint32_t g = 0u; g < kNG; ++g)
            active_pop += uint32_t(__builtin_popcount(
                hb.oracle_active[size_t(z) * kNG + g]));
    }
    return found;
}

struct ParityDiffs {
    uint32_t v2_mid = 0u, v3_mid = 0u, uf_mid = 0u;
    uint32_t v2_active = 0u, v3_active = 0u, uf_active = 0u;
    uint32_t v2_force = 0u, v3_force = 0u, uf_force = 0u;
    uint32_t v2_mask = 0u, v3_mask = 0u, uf_mask = 0u;
    uint32_t v2v3_mid = 0u, v2v3_active = 0u, v2v3_force = 0u, v2v3_err = 0u;
    uint32_t uf_v3_mid = 0u, uf_v3_active = 0u, uf_v3_force = 0u, uf_v3_err = 0u;
    uint32_t neg_zero = 0u;
    uint32_t err_oracle = 0u, err_v2 = 0u, err_v3 = 0u, err_unfused = 0u;
    uint32_t err_v2_diff = 0u, err_v3_diff = 0u, err_uf_diff = 0u;
    bool ok() const {
        return v2_mid == 0u && v3_mid == 0u && uf_mid == 0u &&
               v2_active == 0u && v3_active == 0u && uf_active == 0u &&
               v2_force == 0u && v3_force == 0u && uf_force == 0u &&
               v2_mask == 0u && v3_mask == 0u && uf_mask == 0u &&
               v2v3_mid == 0u && v2v3_active == 0u && v2v3_force == 0u &&
               v2v3_err == 0u && uf_v3_mid == 0u && uf_v3_active == 0u &&
               uf_v3_force == 0u && uf_v3_err == 0u && neg_zero == 0u &&
               err_v2_diff == 0u && err_v3_diff == 0u && err_uf_diff == 0u;
    }
};

bool read_back(DeviceBuffers& db, HostBuffers& hb, size_t mid_elems,
               size_t mask_elems, uint32_t& err_host) {
    if (!bench_hip_ok(hipMemcpy(hb.read_mid.data(), db.mid, mid_elems * 4u,
                                hipMemcpyDeviceToHost),
                      "copy_mid") ||
        !bench_hip_ok(hipMemcpy(hb.read_active.data(), db.active_mask,
                                mask_elems * 4u, hipMemcpyDeviceToHost),
                      "copy_active") ||
        !bench_hip_ok(hipMemcpy(hb.read_force.data(), db.force_mask,
                                mask_elems * 4u, hipMemcpyDeviceToHost),
                      "copy_force") ||
        !bench_hip_ok(hipMemcpy(&err_host, db.err, 4u, hipMemcpyDeviceToHost),
                      "copy_err"))
        return false;
    return true;
}

uint32_t w2_mask_diffs(const HostBuffers& hb, const std::vector<uint32_t>& active,
                       const std::vector<uint32_t>& force, size_t mask_elems) {
    uint32_t d = 0u;
    for (size_t i = 0; i < mask_elems; ++i)
        if ((active[i] | force[i]) != hb.w2_ref[i]) d = sat_add_u32(d, 1u);
    return d;
}

// Run all three parity arms (each after output poisoning) and compare against
// the CPU oracle, each other, and the W2 v2 mask contract.
bool run_parity_point(DeviceBuffers& db, HostBuffers& hb, const CompactRouteTable& table,
                      uint32_t U, uint32_t M, uint32_t top_k, uint32_t oracle_err,
                      ParityDiffs& diffs) {
    const size_t mid_elems = size_t(M) * top_k * kN;
    const size_t mask_elems = size_t(U) * kNG;
    build_w2_v2_masks_host(hb.oracle_mid.data(), hb.force_static.data(), table, U, M,
                           kN, top_k, kArena, hb.w2_ref.data());
    diffs = ParityDiffs{};
    diffs.err_oracle = oracle_err;

    // Arm A: v2 fused baseline.
    uint32_t err_v2 = 0u;
    if (!prepare_parity_arm(db)) return false;
    if (!bench_hip_ok(v2base::launch_fused(
                          db.x, db.nibbles, db.scales, db.force_static, db.route,
                          db.mid, db.active_mask, db.force_mask, db.err, U, M, kN,
                          kK, top_k, kArena),
                      "parity_v2_fused") ||
        !bench_hip_ok(hipDeviceSynchronize(), "parity_v2_sync"))
        return false;
    if (!read_back(db, hb, mid_elems, mask_elems, err_v2)) return false;
    diffs.err_v2 = err_v2;
    diffs.err_v2_diff = (err_v2 != oracle_err) ? 1u : 0u;
    diffs.v2_mid = float_bits_diffs(hb.oracle_mid, hb.read_mid, mid_elems);
    diffs.v2_active = u32_diffs(hb.oracle_active, hb.read_active, mask_elems);
    diffs.v2_force = u32_diffs(hb.oracle_force, hb.read_force, mask_elems);
    diffs.v2_mask = w2_mask_diffs(hb, hb.read_active, hb.read_force, mask_elems);
    diffs.neg_zero = sat_add_u32(diffs.neg_zero,
                                 count_neg_zero(hb.read_mid, mid_elems));
    std::copy(hb.read_mid.begin(), hb.read_mid.begin() + mid_elems,
              hb.v2_mid.begin());
    std::copy(hb.read_active.begin(), hb.read_active.begin() + mask_elems,
              hb.v2_active.begin());
    std::copy(hb.read_force.begin(), hb.read_force.begin() + mask_elems,
              hb.v2_force.begin());

    // Unfused v3 baseline: W1 unfused kernel + standalone bitmask builder.
    uint32_t err_unfused = 0u;
    if (!prepare_parity_arm(db)) return false;
    if (!bench_hip_ok(w1_launch_unfused(db.x, db.nibbles, db.scales, db.route,
                                        db.mid, db.err, U, M, kN, kK, top_k,
                                        kArena),
                      "parity_unfused") ||
        !bench_hip_ok(w1_launch_bitmask_build(
                          db.mid, db.force_static, db.route, db.active_mask,
                          db.force_mask, db.err, U, M, kN, top_k, kArena),
                      "parity_builder") ||
        !bench_hip_ok(hipDeviceSynchronize(), "parity_unfused_sync"))
        return false;
    if (!read_back(db, hb, mid_elems, mask_elems, err_unfused)) return false;
    diffs.err_unfused = err_unfused;
    diffs.err_uf_diff = (err_unfused != oracle_err) ? 1u : 0u;
    diffs.uf_mid = float_bits_diffs(hb.oracle_mid, hb.read_mid, mid_elems);
    diffs.uf_active = u32_diffs(hb.oracle_active, hb.read_active, mask_elems);
    diffs.uf_force = u32_diffs(hb.oracle_force, hb.read_force, mask_elems);
    diffs.uf_mask = w2_mask_diffs(hb, hb.read_active, hb.read_force, mask_elems);
    diffs.neg_zero = sat_add_u32(diffs.neg_zero,
                                 count_neg_zero(hb.read_mid, mid_elems));
    std::copy(hb.read_mid.begin(), hb.read_mid.begin() + mid_elems,
              hb.unfused_mid.begin());
    std::copy(hb.read_active.begin(), hb.read_active.begin() + mask_elems,
              hb.unfused_active.begin());
    std::copy(hb.read_force.begin(), hb.read_force.begin() + mask_elems,
              hb.unfused_force.begin());

    // Arm B: v3 fused kernel.
    uint32_t err_v3 = 0u;
    if (!prepare_parity_arm(db)) return false;
    if (!bench_hip_ok(w1_launch_fused(
                          db.x, db.nibbles, db.scales, db.force_static, db.route,
                          db.mid, db.active_mask, db.force_mask, db.err, U, M,
                          kN, kK, top_k, kArena),
                      "parity_v3_fused") ||
        !bench_hip_ok(hipDeviceSynchronize(), "parity_v3_sync"))
        return false;
    if (!read_back(db, hb, mid_elems, mask_elems, err_v3)) return false;
    diffs.err_v3 = err_v3;
    diffs.err_v3_diff = (err_v3 != oracle_err) ? 1u : 0u;
    diffs.v3_mid = float_bits_diffs(hb.oracle_mid, hb.read_mid, mid_elems);
    diffs.v3_active = u32_diffs(hb.oracle_active, hb.read_active, mask_elems);
    diffs.v3_force = u32_diffs(hb.oracle_force, hb.read_force, mask_elems);
    diffs.v3_mask = w2_mask_diffs(hb, hb.read_active, hb.read_force, mask_elems);
    diffs.neg_zero = sat_add_u32(diffs.neg_zero,
                                 count_neg_zero(hb.read_mid, mid_elems));
    diffs.v2v3_mid = float_bits_diffs(hb.v2_mid, hb.read_mid, mid_elems);
    diffs.v2v3_active = u32_diffs(hb.v2_active, hb.read_active, mask_elems);
    diffs.v2v3_force = u32_diffs(hb.v2_force, hb.read_force, mask_elems);
    diffs.v2v3_err = (err_v2 != err_v3) ? 1u : 0u;
    diffs.uf_v3_mid =
        float_bits_diffs(hb.unfused_mid, hb.read_mid, mid_elems);
    diffs.uf_v3_active = u32_diffs(hb.unfused_active, hb.read_active, mask_elems);
    diffs.uf_v3_force = u32_diffs(hb.unfused_force, hb.read_force, mask_elems);
    diffs.uf_v3_err = (err_unfused != err_v3) ? 1u : 0u;
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    const Args args = parse_args(argc, argv);

    int dev_count = 0;
    if (!bench_hip_ok(hipGetDeviceCount(&dev_count), "get_device_count") ||
        dev_count <= 0) {
        std::fprintf(stderr, "BENCH_NO_DEVICE\n");
        return 1;
    }
    hipDeviceProp_t prop{};
    if (!bench_hip_ok(hipGetDeviceProperties(&prop, 0), "get_device_props") ||
        !bench_hip_ok(hipSetDevice(0), "set_device"))
        return 1;
    std::printf(
        "BENCH_DEVICE arch=%s N=%u K=%u NG=%u G=%u arena=%u flush_mb=%u reps=%u "
        "warmup=%u\n",
        prop.gcnArchName, kN, kK, kNG, kG, kArena, args.flush_mb, args.reps,
        args.warmup);

    DeviceBuffers db;
    if (!db.alloc(args.flush_mb)) return 1;
    EventPair ev;
    if (!ev.create()) return 1;
    HostBuffers hb;
    for (size_t i = 0; i < hb.force_static.size(); ++i)
        hb.force_static[i] = uint32_t(sm64(0x5EEDull + i)) & 0x00000001u;
    if (!bench_hip_ok(hipMemcpy(db.force_static, hb.force_static.data(),
                                size_t(kArena) * kNG * 4u, hipMemcpyHostToDevice),
                      "copy_force_static"))
        return 1;

    const double svals[4] = {0.0, 0.70, 0.85, 0.90};
    const uint32_t Ms[2] = {4u, 1u};
    const uint32_t Us[2] = {36u, 10u};
    const size_t weight_bytes_scale = size_t(kFlashW1ExpertBytes);

    bool all_parity_ok = true;
    uint32_t parity_points = 0u;
    bool rc_ok = true;

    auto flush_and_sync = [&]() -> bool {
        if (db.flush != nullptr && db.flush_u32 > 0u) {
            const uint32_t gx =
                std::min(ceil_div_u32(db.flush_u32, 256u), 1024u);
            hipLaunchKernelGGL(w1_flush_kernel, dim3(gx, 1u, 1u), dim3(256u, 1u, 1u),
                               0, nullptr, db.flush, db.flush_u32);
            if (!bench_hip_ok(hipGetLastError(), "launch_flush")) return false;
        }
        return bench_hip_ok(hipDeviceSynchronize(), "sync_flush");
    };

    std::printf("SWEEP_BEGIN\n");
    for (uint32_t cfg = 0u; cfg < 2u && rc_ok; ++cfg) {
        const uint32_t M = Ms[cfg];
        const uint32_t U_target = Us[cfg];
        std::vector<int32_t> ids;
        uint32_t U_host = 0u;
        if (!make_route(M, kTopKUsed, U_host, ids) || U_host != U_target) {
            std::fprintf(stderr, "BENCH_ROUTE_FAIL M=%u\n", M);
            rc_ok = false;
            break;
        }
        CompactRouteTable table{};
        uint32_t U_table = 0u;
        const uint32_t rt_err = compact_route_table_impl(ids.data(), M, kTopKUsed,
                                                         kArena, &table, &U_table);
        if (rt_err != kErrNone || U_table != U_target) {
            std::fprintf(stderr, "BENCH_ROUTE_IMPL_FAIL err=%u U=%u\n", rt_err,
                         U_table);
            rc_ok = false;
            break;
        }
        if (!bench_hip_ok(hipMemcpy(db.route, &table, sizeof(table),
                                    hipMemcpyHostToDevice),
                          "copy_route")) {
            rc_ok = false;
            break;
        }

        for (uint32_t si = 0u; si < 4u && rc_ok; ++si) {
            const double s = svals[si];
            const uint64_t seed = 0xA17E5EEDull ^ (uint64_t(M) << 24) ^
                                  uint64_t(si * 0x10001u);
            make_x_sweep(hb, M, seed + 1u);
            if (!bench_hip_ok(hipMemcpy(db.x, hb.x.data(), size_t(M) * kK * 4u,
                                        hipMemcpyHostToDevice),
                              "copy_x") ||
                !bench_hip_ok(hipMemset(db.err, 0, 4u), "memset_err_upload"))
                return 1;
            std::fill(hb.oracle_mid.begin(), hb.oracle_mid.end(), 0.0f);
            std::fill(hb.oracle_active.begin(), hb.oracle_active.end(), 0u);
            std::fill(hb.oracle_force.begin(), hb.oracle_force.end(), 0u);
            uint32_t oracle_err = kErrNone;
            uint64_t active_pop = 0u;
            for (uint32_t e = 0u; e < U_table; ++e) {
                if (!upload_expert_and_oracle(db, hb, table, U_table, M, kTopKUsed, e,
                                              s, seed, false, oracle_err, active_pop)) {
                    rc_ok = false;
                    break;
                }
            }
            if (!rc_ok) break;

            ParityDiffs diffs;
            if (!run_parity_point(db, hb, table, U_table, M, kTopKUsed, oracle_err,
                                  diffs)) {
                rc_ok = false;
                break;
            }
            const size_t mid_elems = size_t(M) * kTopKUsed * kN;
            uint64_t zeros = 0u;
            for (size_t i = 0; i < mid_elems; ++i)
                if (f32_to_bits(hb.oracle_mid[i]) == 0u) ++zeros;
            const uint32_t active_count =
                kN - uint32_t(std::llround(s * double(kN)));
            const size_t zeros_per_row = size_t(kN - active_count);
            const bool fixture_ok =
                (zeros == size_t(M) * kTopKUsed * zeros_per_row) &&
                (active_pop == uint64_t(U_table) * uint64_t(active_count));
            const bool err_zero = diffs.err_oracle == 0u && diffs.err_v2 == 0u &&
                                  diffs.err_v3 == 0u && diffs.err_unfused == 0u;
            const bool parity_ok = diffs.ok() && fixture_ok && err_zero;
            ++parity_points;
            const double zero_frac = double(zeros) / double(mid_elems);
            const double active_frac =
                double(active_pop) / double(size_t(U_table) * kN);

            // Warmup each arm with a cold flush.
            for (uint32_t w = 0u; w < args.warmup && rc_ok; ++w) {
                if (!flush_and_sync() ||
                    !bench_hip_ok(v2base::launch_fused(
                                      db.x, db.nibbles, db.scales, db.force_static,
                                      db.route, db.mid, db.active_mask,
                                      db.force_mask, db.err, U_table, M, kN, kK,
                                      kTopKUsed, kArena),
                                  "warm_v2") ||
                    !bench_hip_ok(w1_launch_fused(
                                      db.x, db.nibbles, db.scales, db.force_static,
                                      db.route, db.mid, db.active_mask,
                                      db.force_mask, db.err, U_table, M, kN, kK,
                                      kTopKUsed, kArena),
                                  "warm_v3") ||
                    !bench_hip_ok(w1_launch_unfused(db.x, db.nibbles, db.scales,
                                                    db.route, db.mid, db.err,
                                                    U_table, M, kN, kK, kTopKUsed,
                                                    kArena),
                                  "warm_unfused") ||
                    !bench_hip_ok(w1_launch_bitmask_build(
                                      db.mid, db.force_static, db.route,
                                      db.active_mask, db.force_mask, db.err, U_table,
                                      M, kN, kTopKUsed, kArena),
                                  "warm_builder") ||
                    !bench_hip_ok(hipDeviceSynchronize(), "warm_sync"))
                    rc_ok = false;
            }
            if (!rc_ok) break;

            std::vector<float> v2_ms, v3_ms, unfused_ms;
            v2_ms.reserve(args.reps);
            v3_ms.reserve(args.reps);
            unfused_ms.reserve(args.reps);
            for (uint32_t r = 0u; r < args.reps && rc_ok; ++r) {
                const bool v2_first = ((r & 1u) == 0u);
                for (uint32_t j = 0u; j < 2u; ++j) {
                    const bool run_v2 = (j == 0u) ? v2_first : !v2_first;
                    if (!flush_and_sync()) {
                        rc_ok = false;
                        break;
                    }
                    if (!bench_hip_ok(hipEventRecord(ev.start, nullptr),
                                      "record_start")) {
                        rc_ok = false;
                        break;
                    }
                    const hipError_t le =
                        run_v2 ? v2base::launch_fused(
                                     db.x, db.nibbles, db.scales, db.force_static,
                                     db.route, db.mid, db.active_mask,
                                     db.force_mask, db.err, U_table, M, kN, kK,
                                     kTopKUsed, kArena)
                               : w1_launch_fused(
                                     db.x, db.nibbles, db.scales, db.force_static,
                                     db.route, db.mid, db.active_mask,
                                     db.force_mask, db.err, U_table, M, kN, kK,
                                     kTopKUsed, kArena);
                    if (!bench_hip_ok(le, run_v2 ? "timed_v2" : "timed_v3") ||
                        !bench_hip_ok(hipEventRecord(ev.stop, nullptr),
                                      "record_stop") ||
                        !bench_hip_ok(hipEventSynchronize(ev.stop), "sync_stop")) {
                        rc_ok = false;
                        break;
                    }
                    float ms = 0.0f;
                    if (!bench_hip_ok(hipEventElapsedTime(&ms, ev.start, ev.stop),
                                      "elapsed")) {
                        rc_ok = false;
                        break;
                    }
                    if (run_v2) v2_ms.push_back(ms);
                    else v3_ms.push_back(ms);
                }
                if (!rc_ok) break;
                if (!flush_and_sync()) {
                    rc_ok = false;
                    break;
                }
                if (!bench_hip_ok(hipEventRecord(ev.start, nullptr),
                                  "record_start_u")) {
                    rc_ok = false;
                    break;
                }
                hipError_t le = w1_launch_unfused(db.x, db.nibbles, db.scales,
                                                  db.route, db.mid, db.err, U_table,
                                                  M, kN, kK, kTopKUsed, kArena);
                if (le == hipSuccess)
                    le = w1_launch_bitmask_build(
                        db.mid, db.force_static, db.route, db.active_mask,
                        db.force_mask, db.err, U_table, M, kN, kTopKUsed, kArena);
                if (!bench_hip_ok(le, "timed_unfused") ||
                    !bench_hip_ok(hipEventRecord(ev.stop, nullptr),
                                  "record_stop_u") ||
                    !bench_hip_ok(hipEventSynchronize(ev.stop), "sync_stop_u")) {
                    rc_ok = false;
                    break;
                }
                float ms = 0.0f;
                if (!bench_hip_ok(hipEventElapsedTime(&ms, ev.start, ev.stop),
                                  "elapsed_u")) {
                    rc_ok = false;
                    break;
                }
                unfused_ms.push_back(ms);
            }
            if (!rc_ok) break;

            // Standalone builder timing (cold flush + sync before each launch).
            double build_sum_ms = 0.0;
            for (uint32_t r = 0u; r < args.reps && rc_ok; ++r) {
                if (!flush_and_sync()) {
                    rc_ok = false;
                    break;
                }
                if (!bench_hip_ok(hipEventRecord(ev.start, nullptr),
                                  "build_record_start")) {
                    rc_ok = false;
                    break;
                }
                const hipError_t le = w1_launch_bitmask_build(
                    db.mid, db.force_static, db.route, db.active_mask, db.force_mask,
                    db.err, U_table, M, kN, kTopKUsed, kArena);
                if (!bench_hip_ok(le, "timed_build") ||
                    !bench_hip_ok(hipEventRecord(ev.stop, nullptr),
                                  "build_record_stop") ||
                    !bench_hip_ok(hipEventSynchronize(ev.stop), "build_sync")) {
                    rc_ok = false;
                    break;
                }
                float ms = 0.0f;
                if (!bench_hip_ok(hipEventElapsedTime(&ms, ev.start, ev.stop),
                                  "build_elapsed")) {
                    rc_ok = false;
                    break;
                }
                build_sum_ms += double(ms);
            }
            if (!rc_ok) break;
            const double build_ms = build_sum_ms / double(args.reps);

            const double v2_mean = mean_of(v2_ms);
            const double v3_mean = mean_of(v3_ms);
            const double u_mean = mean_of(unfused_ms);
            const double v2_med = median_of(v2_ms);
            const double v3_med = median_of(v3_ms);
            const double u_med = median_of(unfused_ms);
            const auto [a_min_it, a_max_it] =
                std::minmax_element(v2_ms.begin(), v2_ms.end());
            const auto [b_min_it, b_max_it] =
                std::minmax_element(v3_ms.begin(), v3_ms.end());
            const auto [u_min_it, u_max_it] =
                std::minmax_element(unfused_ms.begin(), unfused_ms.end());
            const double a_min = *a_min_it;
            const double a_max = *a_max_it;
            const double b_min = *b_min_it;
            const double b_max = *b_max_it;
            const double u_min = *u_min_it;
            const double u_max = *u_max_it;
            const double speedup = (v3_med > 0.0) ? v2_med / v3_med : 0.0;
            const double warp_bytes = double(size_t(U_table) * weight_bytes_scale);
            const double v2_gbps = (v2_med > 0.0) ? warp_bytes / (v2_med * 1.0e6) : 0.0;
            const double v3_gbps = (v3_med > 0.0) ? warp_bytes / (v3_med * 1.0e6) : 0.0;
            const double u_gbps = (u_med > 0.0) ? warp_bytes / (u_med * 1.0e6) : 0.0;
            const double saved_ms = u_med - v3_med;
            const bool speed_ok =
                (v2_med > 0.0) && (v3_med > 0.0) && (v3_med < v2_med);
            const bool point_ok = parity_ok && speed_ok;
            if (!point_ok) all_parity_ok = false;
            std::printf(
                "RESULT M=%u U=%u s=%.2f zero_frac=%.4f active_frac=%.4f "
                "v2_ms=%.4f v3_ms=%.4f fused_ms=%.4f v2_mean=%.4f v3_mean=%.4f "
                "fused_mean=%.4f a_min=%.4f a_max=%.4f b_min=%.4f b_max=%.4f "
                "speedup=%.3f speed_ok=%u unfused_ms=%.4f unfused_mean=%.4f u_min=%.4f "
                "u_max=%.4f build_ms=%.5f saved_ms=%.4f v2_gbps=%.2f "
                "v3_gbps=%.2f fused_gbps=%.2f unfused_gbps=%.2f "
                "mid_diffs=%u/%u/%u active_diffs=%u/%u/%u force_diffs=%u/%u/%u "
                "mask_diffs=%u/%u/%u v2v3_diffs=%u/%u/%u/%u "
                "uf_v3_diffs=%u/%u/%u/%u err_oracle=%u err_v2=%u err_v3=%u "
                "err_unfused=%u verdict=%s\n",
                M, U_table, s, zero_frac, active_frac, v2_med, v3_med, v3_med,
                v2_mean, v3_mean, v3_mean, a_min, a_max, b_min, b_max, speedup,
                speed_ok ? 1u : 0u, u_med, u_mean, u_min, u_max, build_ms, saved_ms,
                v2_gbps,
                v3_gbps, v3_gbps, u_gbps, diffs.v2_mid, diffs.v3_mid,
                diffs.uf_mid, diffs.v2_active, diffs.v3_active, diffs.uf_active,
                diffs.v2_force, diffs.v3_force, diffs.uf_force, diffs.v2_mask,
                diffs.v3_mask, diffs.uf_mask, diffs.v2v3_mid, diffs.v2v3_active,
                diffs.v2v3_force, diffs.v2v3_err, diffs.uf_v3_mid,
                diffs.uf_v3_active, diffs.uf_v3_force, diffs.uf_v3_err,
                diffs.err_oracle, diffs.err_v2, diffs.err_v3,
                diffs.err_unfused, point_ok ? "PASS" : "FAIL");
            std::fflush(stdout);
        }
    }

    // Special parity phase: special scales 0/253/254/255, -0/NaN/Inf x.
    bool special_ok = true;
    if (rc_ok) {
        for (uint32_t cfg = 0u; cfg < 2u && rc_ok; ++cfg) {
            const uint32_t M = Ms[cfg];
            const uint32_t U_target = Us[cfg];
            std::vector<int32_t> ids;
            uint32_t U_host = 0u;
            if (!make_route(M, kTopKUsed, U_host, ids)) {
                rc_ok = false;
                break;
            }
            CompactRouteTable table{};
            uint32_t U_table = 0u;
            const uint32_t rt_err = compact_route_table_impl(ids.data(), M, kTopKUsed,
                                                             kArena, &table, &U_table);
            if (rt_err != kErrNone || U_table != U_target ||
                !bench_hip_ok(hipMemcpy(db.route, &table, sizeof(table),
                                        hipMemcpyHostToDevice),
                              "special_copy_route")) {
                rc_ok = false;
                break;
            }
            const uint64_t seed = 0x5EC1A1ull ^ (uint64_t(M) << 20);
            make_x_special(hb, M, seed);
            if (!bench_hip_ok(hipMemcpy(db.x, hb.x.data(), size_t(M) * kK * 4u,
                                        hipMemcpyHostToDevice),
                              "special_copy_x"))
                return 1;
            std::fill(hb.oracle_mid.begin(), hb.oracle_mid.end(), 0.0f);
            std::fill(hb.oracle_active.begin(), hb.oracle_active.end(), 0u);
            std::fill(hb.oracle_force.begin(), hb.oracle_force.end(), 0u);
            uint32_t oracle_err = kErrNone;
            uint64_t active_pop = 0u;
            for (uint32_t e = 0u; e < U_table; ++e) {
                if (!upload_expert_and_oracle(db, hb, table, U_table, M, kTopKUsed, e,
                                              0.0, seed, true, oracle_err,
                                              active_pop)) {
                    rc_ok = false;
                    break;
                }
            }
            if (!rc_ok) break;
            ParityDiffs diffs;
            if (!run_parity_point(db, hb, table, U_table, M, kTopKUsed, oracle_err,
                                  diffs)) {
                rc_ok = false;
                break;
            }
            const uint32_t want_bits = kErrScaleNaN | kErrNonFiniteInput |
                                       kErrNonFiniteCompute;
            const bool bits_ok = (diffs.err_oracle == want_bits) &&
                                 (diffs.err_v2 == want_bits) &&
                                 (diffs.err_v3 == want_bits) &&
                                 (diffs.err_unfused == want_bits);
            const bool ok = diffs.ok() && bits_ok;
            if (!ok) {
                all_parity_ok = false;
                special_ok = false;
            }
            ++parity_points;
            std::printf(
                "SPECIAL M=%u U=%u err_oracle=0x%02x err_v2=0x%02x "
                "err_v3=0x%02x err_unfused=0x%02x err_bits_ok=%u "
                "mid_diffs=%u/%u/%u active_diffs=%u/%u/%u force_diffs=%u/%u/%u "
                "mask_diffs=%u/%u/%u v2v3_diffs=%u/%u/%u/%u "
                "uf_v3_diffs=%u/%u/%u/%u verdict=%s\n",
                M, U_table, diffs.err_oracle, diffs.err_v2, diffs.err_v3,
                diffs.err_unfused, bits_ok ? 1u : 0u, diffs.v2_mid, diffs.v3_mid,
                diffs.uf_mid, diffs.v2_active, diffs.v3_active, diffs.uf_active,
                diffs.v2_force, diffs.v3_force, diffs.uf_force, diffs.v2_mask,
                diffs.v3_mask, diffs.uf_mask, diffs.v2v3_mid, diffs.v2v3_active,
                diffs.v2v3_force, diffs.v2v3_err, diffs.uf_v3_mid,
                diffs.uf_v3_active, diffs.uf_v3_force, diffs.uf_v3_err,
                ok ? "PASS" : "FAIL");
            std::fflush(stdout);
        }
    }

    std::printf("SWEEP_END parity_points=%u parity=%s size_budget_gpu_mib=%.2f "
                "size_budget_host_mib=%.2f size_budget_total_mib=%.2f\n",
                parity_points, (all_parity_ok && rc_ok && special_ok) ? "PASS" : "FAIL",
                double(kGpuTotalMax) / double(kMiB), double(kHostBound) / double(kMiB),
                double(kGpuTotalMax + kHostBound) / double(kMiB));
    return (rc_ok && all_parity_ok && special_ok) ? 0 : 1;
}
