// Zero-scan compact-metadata MXFP4 routed-expert kernels for gfx1151 (wave32).
//
// Launches per MoE layer (route core):
//   1. zeroscan_compact_kernel : 1 CTA x 32 threads (1 wave), builds <=40-entry table.
//   2. zeroscan_w1_kernel      : grid=(ceil(N/4), 1, U), block=128 (4 waves/CTA). U from
//                                launcher when known; grid.z=40 with sentinel early-exit
//                                is also accepted when host does not know U.
//   3. zeroscan_w2_kernel      : grid=(ceil(N/4), 1, U), block=128.
//   4. zeroscan_combine_kernel : grid=(ceil(N/128), M, 1), block=128 (LD310 contract).
//
// Every W1/W2 CTA owns exactly one compact entry (blockIdx.z). No leader election load
// and no slot/chunk scan exist anywhere in the source. Each K block loads one E8M0 scale
// and one 4-B panel word once per wave and shares the decoded weight across all active
// tokens in the entry's 4-bit token_mask (switch on active count outside the K loop so
// inactive-token branches are not executed per block).
//
// Mock syntax check (no hipcc/GPU):
//   clang++ -x c++ -std=c++20 -fsyntax-only -D__HIPCC__ -Imock_hip -I. \
//     -Wall -Wextra -Wpedantic -Wshadow -Werror zeroscan_mxfp4_gfx1151.hip
// Hardware probe (lead cross-build on build host, never on a compute node):
//   hipcc -O3 -std=c++20 --offload-arch=gfx1151 -ffp-contract=off -fno-fast-math \
//     -DZEROSCAN_BUILD_PROBE -I. -o zeroscan_probe zeroscan_mxfp4_gfx1151.hip

#include <hip/hip_runtime.h>

#include "zeroscan_mxfp4_spec.hpp"

namespace zeroscan {

__device__ __forceinline__ void flag_error_dev(uint32_t* err_flag, uint32_t bits) {
    if (err_flag != nullptr && is_ptr_aligned(err_flag, 4u) && bits != kErrNone)
        atomicOr(err_flag, bits);
}

// Tight K-loop specialized by active token count C (1..4). No runtime-indexed local
// array, no chunk scan, no mask branch inside the block loop.
template <uint32_t C, bool FuseRelu2>
__device__ __forceinline__ void zeroscan_k_loop(
    const SwizzlePanel16* __restrict__ tp, const float* __restrict__ a0,
    const float* __restrict__ a1, const float* __restrict__ a2,
    const float* __restrict__ a3, float* __restrict__ d0, float* __restrict__ d1,
    float* __restrict__ d2, float* __restrict__ d3, uint32_t blocks, uint32_t r,
    uint32_t lane, float clamp_scale, uint32_t& local_err) {
    static_assert(C >= 1u && C <= kMaxWindowTokens);
    (void)a1;
    (void)a2;
    (void)a3;
    (void)d1;
    (void)d2;
    (void)d3;
    (void)clamp_scale;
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
        if constexpr (C > 1u) {
            const float x = a1[kcol];
            if (!is_finite_f32(x)) local_err |= kErrNonFiniteInput;
            acc1 = strict_f32_fma(w, x, acc1);
        }
        if constexpr (C > 2u) {
            const float x = a2[kcol];
            if (!is_finite_f32(x)) local_err |= kErrNonFiniteInput;
            acc2 = strict_f32_fma(w, x, acc2);
        }
        if constexpr (C > 3u) {
            const float x = a3[kcol];
            if (!is_finite_f32(x)) local_err |= kErrNonFiniteInput;
            acc3 = strict_f32_fma(w, x, acc3);
        }
    }
    {
        const float total = tree_reduce32_wave(acc0);
        if (lane == 0u) {
            if (!is_finite_f32(total)) local_err |= kErrNonFiniteCompute;
            if constexpr (FuseRelu2) {
                d0[0] = relu2_impl(total, clamp_scale, local_err);
            } else {
                d0[0] = total;
            }
        }
    }
    if constexpr (C > 1u) {
        const float total = tree_reduce32_wave(acc1);
        if (lane == 0u) {
            if (!is_finite_f32(total)) local_err |= kErrNonFiniteCompute;
            if constexpr (FuseRelu2) {
                d1[0] = relu2_impl(total, clamp_scale, local_err);
            } else {
                d1[0] = total;
            }
        }
    }
    if constexpr (C > 2u) {
        const float total = tree_reduce32_wave(acc2);
        if (lane == 0u) {
            if (!is_finite_f32(total)) local_err |= kErrNonFiniteCompute;
            if constexpr (FuseRelu2) {
                d2[0] = relu2_impl(total, clamp_scale, local_err);
            } else {
                d2[0] = total;
            }
        }
    }
    if constexpr (C > 3u) {
        const float total = tree_reduce32_wave(acc3);
        if (lane == 0u) {
            if (!is_finite_f32(total)) local_err |= kErrNonFiniteCompute;
            if constexpr (FuseRelu2) {
                d3[0] = relu2_impl(total, clamp_scale, local_err);
            } else {
                d3[0] = total;
            }
        }
    }
}

template <bool FuseRelu2, bool ActSlotMajor>
__device__ __forceinline__ void zeroscan_gemv_body(
    const float* __restrict__ act, const SwizzlePanel16* __restrict__ panels,
    const CompactRouteTable* __restrict__ route, float* __restrict__ out,
    uint32_t* __restrict__ err_flag, uint32_t M, uint32_t N, uint32_t K, uint32_t top_k,
    uint32_t num_experts, float clamp_scale) {
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const bool bad_launch = w12_bad_launch(
        act, panels, route, out, err_flag, blockDim.x, blockDim.y, blockDim.z, gridDim.x,
        gridDim.y, gridDim.z, N);
    const uint32_t dim_err =
        w12_dim_error(M, N, K, top_k, num_experts, clamp_scale, FuseRelu2);
    if (bad_launch || dim_err != kErrNone) {
        if (blockIdx.x == 0u && blockIdx.y == 0u && blockIdx.z == 0u && tid == 0u)
            flag_error_dev(err_flag, (bad_launch ? kErrLaunchContract : 0u) | dim_err);
        return;
    }
    const uint32_t row = blockIdx.x * 4u + wave;
    if (row >= N) return;
    const uint32_t z = blockIdx.z;
    const CompactRouteEntry entry = route->entries[z];
    const uint32_t entry_err = route_entry_error(entry, M, top_k, num_experts);
    if (entry_err != kErrNone) {
        flag_error_dev(err_flag, entry_err);
        return;
    }
    if (entry.expert_id == kNoExpert) return;

    const uint32_t mask = uint32_t(entry.token_mask);
    uint32_t n = 0u;
    uint32_t o0 = 0u, o1 = 0u, o2 = 0u, o3 = 0u;
    uint32_t a0r = 0u, a1r = 0u, a2r = 0u, a3r = 0u;
    if ((mask & 1u) != 0u) {
        o0 = uint32_t(entry.slot_indices[0]);
        a0r = ActSlotMajor ? o0 : 0u;
        n = 1u;
    }
    if ((mask & 2u) != 0u) {
        const uint32_t o = 1u * top_k + uint32_t(entry.slot_indices[1]);
        const uint32_t ar = ActSlotMajor ? o : 1u;
        if (n == 0u) {
            o0 = o;
            a0r = ar;
        } else {
            o1 = o;
            a1r = ar;
        }
        ++n;
    }
    if ((mask & 4u) != 0u) {
        const uint32_t o = 2u * top_k + uint32_t(entry.slot_indices[2]);
        const uint32_t ar = ActSlotMajor ? o : 2u;
        if (n == 0u) {
            o0 = o;
            a0r = ar;
        } else if (n == 1u) {
            o1 = o;
            a1r = ar;
        } else {
            o2 = o;
            a2r = ar;
        }
        ++n;
    }
    if ((mask & 8u) != 0u) {
        const uint32_t o = 3u * top_k + uint32_t(entry.slot_indices[3]);
        const uint32_t ar = ActSlotMajor ? o : 3u;
        if (n == 0u) {
            o0 = o;
            a0r = ar;
        } else if (n == 1u) {
            o1 = o;
            a1r = ar;
        } else if (n == 2u) {
            o2 = o;
            a2r = ar;
        } else {
            o3 = o;
            a3r = ar;
        }
        ++n;
    }

    const uint32_t blocks = K / kMxfp4Block;
    const uint32_t tiles = N / kSwizzleTileN;
    const uint32_t tile_n = row >> 4;
    const uint32_t r = row & 15u;
    const uint64_t pp = uint64_t(tiles) * uint64_t(blocks);
    const SwizzlePanel16* tp = panels + size_t(entry.expert_id) * pp +
                               size_t(tile_n) * uint64_t(blocks);
    const float* ap0 = act + size_t(a0r) * K;
    const float* ap1 = (n > 1u) ? (act + size_t(a1r) * K) : ap0;
    const float* ap2 = (n > 2u) ? (act + size_t(a2r) * K) : ap0;
    const float* ap3 = (n > 3u) ? (act + size_t(a3r) * K) : ap0;
    float* dp0 = out + size_t(o0) * N + row;
    float* dp1 = (n > 1u) ? (out + size_t(o1) * N + row) : dp0;
    float* dp2 = (n > 2u) ? (out + size_t(o2) * N + row) : dp0;
    float* dp3 = (n > 3u) ? (out + size_t(o3) * N + row) : dp0;

    uint32_t local_err = kErrNone;
    switch (n) {
        case 1u:
            zeroscan_k_loop<1u, FuseRelu2>(tp, ap0, ap1, ap2, ap3, dp0, dp1, dp2, dp3,
                                           blocks, r, lane, clamp_scale, local_err);
            break;
        case 2u:
            zeroscan_k_loop<2u, FuseRelu2>(tp, ap0, ap1, ap2, ap3, dp0, dp1, dp2, dp3,
                                           blocks, r, lane, clamp_scale, local_err);
            break;
        case 3u:
            zeroscan_k_loop<3u, FuseRelu2>(tp, ap0, ap1, ap2, ap3, dp0, dp1, dp2, dp3,
                                           blocks, r, lane, clamp_scale, local_err);
            break;
        case 4u:
            zeroscan_k_loop<4u, FuseRelu2>(tp, ap0, ap1, ap2, ap3, dp0, dp1, dp2, dp3,
                                           blocks, r, lane, clamp_scale, local_err);
            break;
        default:
            local_err |= kErrRouteTable;
            break;
    }
    if (local_err != kErrNone) flag_error_dev(err_flag, local_err);
}

__launch_bounds__(128)
__global__ void zeroscan_w1_kernel(
    const float* __restrict__ x_lat, const SwizzlePanel16* __restrict__ w1,
    const CompactRouteTable* __restrict__ route, float* __restrict__ mid,
    uint32_t* __restrict__ err_flag, uint32_t M, uint32_t N, uint32_t K, uint32_t top_k,
    uint32_t num_experts, float clamp_scale) {
    zeroscan_gemv_body<true, false>(x_lat, w1, route, mid, err_flag, M, N, K, top_k,
                                    num_experts, clamp_scale);
}

__launch_bounds__(128)
__global__ void zeroscan_w2_kernel(
    const float* __restrict__ mid, const SwizzlePanel16* __restrict__ w2,
    const CompactRouteTable* __restrict__ route, float* __restrict__ slot_partial,
    uint32_t* __restrict__ err_flag, uint32_t M, uint32_t N, uint32_t K, uint32_t top_k,
    uint32_t num_experts) {
    zeroscan_gemv_body<false, true>(mid, w2, route, slot_partial, err_flag, M, N, K,
                                    top_k, num_experts, 1.0f);
}

__launch_bounds__(128)
__global__ void zeroscan_combine_kernel(
    const float* __restrict__ slot_partial_f32, const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights, float* __restrict__ out_f32,
    uint32_t* __restrict__ err_flag, uint32_t M, uint32_t N, uint32_t top_k,
    uint32_t num_experts) {
    const uint32_t tid = threadIdx.x;
    const uint32_t m = blockIdx.y;
    const uint64_t col64 = uint64_t(blockIdx.x) * uint64_t(blockDim.x) + uint64_t(tid);
    const bool bad_launch = combine_bad_launch(
        slot_partial_f32, topk_ids, topk_weights, out_f32, err_flag, blockDim.x,
        blockDim.y, blockDim.z, gridDim.x, gridDim.y, gridDim.z, M, N);
    const uint32_t dim_err = combine_dim_error(M, N, top_k, num_experts);
    if (bad_launch || dim_err != kErrNone) {
        if (blockIdx.x == 0u && blockIdx.y == 0u && blockIdx.z == 0u && tid == 0u)
            flag_error_dev(err_flag, (bad_launch ? kErrLaunchContract : 0u) | dim_err);
        return;
    }
    if (m >= M || col64 >= uint64_t(N)) return;
    const uint32_t col = uint32_t(col64);
    float combined = 0.0f;
    uint32_t local_err = kErrNone;
    for (uint32_t slot = 0u; slot < top_k; ++slot) {
        const int32_t eid = topk_ids[size_t(m) * top_k + slot];
        if (eid == -1) continue;
        if (eid < -1 || static_cast<uint32_t>(eid) >= num_experts) {
            local_err |= kErrExpertOob;
            continue;
        }
        const float rw = topk_weights[size_t(m) * top_k + slot];
        const float sv = slot_partial_f32[(size_t(m) * top_k + slot) * N + col];
        if (!is_finite_f32(rw)) local_err |= kErrNonFiniteInput;
        if (!is_finite_f32(sv)) local_err |= kErrNonFiniteCompute;
        combined = strict_mul_then_add(combined, rw, sv);
    }
    if (!is_finite_f32(combined)) local_err |= kErrNonFiniteCompute;
    out_f32[size_t(m) * N + col] = combined;
    if (local_err != kErrNone) flag_error_dev(err_flag, local_err);
}

// One-wave deterministic compaction (1 CTA x 32 threads, lane 0 serial bounded loop).
__launch_bounds__(32)
__global__ void zeroscan_compact_kernel(
    const int32_t* __restrict__ topk_ids, CompactRouteTable* __restrict__ route_table,
    uint32_t* __restrict__ route_count, uint32_t* __restrict__ err_flag, uint32_t M,
    uint32_t top_k, uint32_t num_experts) {
    const uint32_t tid = threadIdx.x;
    const bool bad_launch = compact_bad_launch(
        topk_ids, route_table, route_count, err_flag, blockDim.x, blockDim.y, blockDim.z,
        gridDim.x, gridDim.y, gridDim.z);
    const uint32_t dim_err = compact_dim_error(M, top_k, num_experts);
    if (bad_launch || dim_err != kErrNone) {
        if (blockIdx.x == 0u && blockIdx.y == 0u && blockIdx.z == 0u && tid == 0u)
            flag_error_dev(err_flag, (bad_launch ? kErrLaunchContract : 0u) | dim_err);
        return;
    }
    if (blockIdx.x != 0u || blockIdx.y != 0u || blockIdx.z != 0u) return;
    if (tid != 0u) return;
    uint32_t U = 0u;
    const uint32_t local_err =
        compact_route_table_impl(topk_ids, M, top_k, num_experts, route_table, &U);
    if (route_count != nullptr) *route_count = U;
    if (local_err != kErrNone) flag_error_dev(err_flag, local_err);
}

// ---------------------------------------------------------------------------
// Host launch helpers (turnkey for the HW probe / integration).
// ---------------------------------------------------------------------------
inline hipError_t zeroscan_launch_compact(const int32_t* topk_ids,
                                          CompactRouteTable* route_table,
                                          uint32_t* route_count, uint32_t* err_flag,
                                          uint32_t M, uint32_t top_k, uint32_t num_experts,
                                          hipStream_t stream = nullptr) {
    hipLaunchKernelGGL(zeroscan_compact_kernel, dim3(1u, 1u, 1u), dim3(32u, 1u, 1u), 0,
                       stream, topk_ids, route_table, route_count, err_flag, M, top_k,
                       num_experts);
    return hipGetLastError();
}

inline hipError_t zeroscan_launch_w1(const float* x_lat, const SwizzlePanel16* w1,
                                     const CompactRouteTable* route, float* mid,
                                     uint32_t* err_flag, uint32_t M, uint32_t N,
                                     uint32_t K, uint32_t top_k, uint32_t num_experts,
                                     uint32_t U, float clamp_scale,
                                     hipStream_t stream = nullptr) {
    if (U == 0u) return hipSuccess;
    const uint32_t gx = ceil_div_u32(N, 4u);
    const dim3 grid(gx == 0u ? 1u : gx, 1u, U);
    hipLaunchKernelGGL(zeroscan_w1_kernel, grid, dim3(128u, 1u, 1u), 0, stream, x_lat, w1,
                       route, mid, err_flag, M, N, K, top_k, num_experts, clamp_scale);
    return hipGetLastError();
}

inline hipError_t zeroscan_launch_w2(const float* mid, const SwizzlePanel16* w2,
                                     const CompactRouteTable* route, float* slot_partial,
                                     uint32_t* err_flag, uint32_t M, uint32_t N,
                                     uint32_t K, uint32_t top_k, uint32_t num_experts,
                                     uint32_t U, hipStream_t stream = nullptr) {
    if (U == 0u) return hipSuccess;
    const uint32_t gx = ceil_div_u32(N, 4u);
    const dim3 grid(gx == 0u ? 1u : gx, 1u, U);
    hipLaunchKernelGGL(zeroscan_w2_kernel, grid, dim3(128u, 1u, 1u), 0, stream, mid, w2,
                       route, slot_partial, err_flag, M, N, K, top_k, num_experts);
    return hipGetLastError();
}

inline hipError_t zeroscan_launch_combine(const float* slot_partial,
                                          const int32_t* topk_ids,
                                          const float* topk_weights, float* out_f32,
                                          uint32_t* err_flag, uint32_t M, uint32_t N,
                                          uint32_t top_k, uint32_t num_experts,
                                          hipStream_t stream = nullptr) {
    const uint32_t gx = ordered_elem_grid_x(N, 128u);
    const dim3 grid(gx == 0u ? 1u : gx, M == 0u ? 1u : M, 1u);
    hipLaunchKernelGGL(zeroscan_combine_kernel, grid, dim3(128u, 1u, 1u), 0, stream,
                       slot_partial, topk_ids, topk_weights, out_f32, err_flag, M, N,
                       top_k, num_experts);
    return hipGetLastError();
}

}  // namespace zeroscan

#if defined(ZEROSCAN_BUILD_PROBE)
// Minimal single-layer hardware disproof probe (synthetic panels, tiny geometry).
// Build on the build host only:
//   hipcc -O3 -std=c++20 --offload-arch=gfx1151 -ffp-contract=off -fno-fast-math \
//     -DZEROSCAN_BUILD_PROBE -I. -o zeroscan_probe zeroscan_mxfp4_gfx1151.hip
// Any nonzero diff, err bit, or FNV mismatch falsifies device parity/launch claims.
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

uint64_t probe_sm64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

uint64_t probe_fnv64(const void* p, size_t n) {
    const uint8_t* b = static_cast<const uint8_t*>(p);
    uint64_t h = 0xCBF29CE484222325ull;
    for (size_t i = 0; i < n; ++i) {
        h ^= b[i];
        h *= 0x100000001B3ull;
    }
    return h;
}

int probe_bitdiff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return 999999;
    int d = 0;
    for (size_t i = 0; i < a.size(); ++i)
        if (zeroscan::f32_to_bits(a[i]) != zeroscan::f32_to_bits(b[i])) ++d;
    return d;
}

int probe_check(const char* what, hipError_t e) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "PROBE_HIP_ERROR %s %d\n", what, int(e));
        return 1;
    }
    return 0;
}

}  // namespace

int main() {
    using namespace zeroscan;
    const uint32_t M = 4u, top_k = 10u, U = 36u, E = U;
    const uint32_t K_w1 = 64u, N_w1 = 96u, N_w2 = 48u;
    const uint32_t w1_tiles = N_w1 / 16u, w1_blocks = K_w1 / 32u;
    const uint32_t w2_tiles = N_w2 / 16u, w2_blocks = N_w1 / 32u;
    std::vector<SwizzlePanel16> w1h(size_t(E) * w1_tiles * w1_blocks);
    std::vector<SwizzlePanel16> w2h(size_t(E) * w2_tiles * w2_blocks);
    for (size_t i = 0; i < w1h.size(); ++i) {
        for (uint32_t r = 0; r < 16u; ++r) {
            const uint64_t z = probe_sm64(0x1111ull + i * 16u + r);
            w1h[i].scales[r] = uint8_t(123u + (z % 5u));
            for (uint32_t b = 0; b < 16u; ++b)
                w1h[i].data[r][b] = uint8_t(probe_sm64(z + 17u + b) & 0xFFu);
        }
    }
    for (size_t i = 0; i < w2h.size(); ++i) {
        for (uint32_t r = 0; r < 16u; ++r) {
            const uint64_t z = probe_sm64(0x2222ull + i * 16u + r);
            w2h[i].scales[r] = uint8_t(123u + (z % 5u));
            for (uint32_t b = 0; b < 16u; ++b)
                w2h[i].data[r][b] = uint8_t(probe_sm64(z + 17u + b) & 0xFFu);
        }
    }
    std::vector<int32_t> ids(size_t(M) * top_k);
    for (uint32_t p = 0; p < M; ++p)
        for (uint32_t s = 0; s < top_k; ++s)
            ids[size_t(p) * top_k + s] = int32_t((p * top_k + s) % U);
    std::vector<float> xh(size_t(M) * K_w1);
    for (size_t i = 0; i < xh.size(); ++i) {
        const int32_t v = int32_t((probe_sm64(0x3333ull + i) >> 40) & 0x3FFu) - 512;
        xh[i] = float(v) / 512.0f;
    }
    std::vector<float> wts(size_t(M) * top_k);
    for (size_t i = 0; i < wts.size(); ++i)
        wts[i] = 0.0625f + float((probe_sm64(0x4444ull + i) >> 40) & 7u) * 0.03125f;

    const HostLayerOutput ref = run_layer_host(xh.data(), w1h.data(), w2h.data(), M, N_w1,
                                               K_w1, N_w2, top_k, E, ids.data(),
                                               wts.data(), kClampScale);

    SwizzlePanel16* dw1 = nullptr;
    SwizzlePanel16* dw2 = nullptr;
    float* dx = nullptr;
    int32_t* dids = nullptr;
    float* dwts = nullptr;
    CompactRouteTable* dtable = nullptr;
    uint32_t* dcount = nullptr;
    uint32_t* derr = nullptr;
    float* dmid = nullptr;
    float* dslot = nullptr;
    float* dout = nullptr;
    if (probe_check("malloc", hipMalloc(reinterpret_cast<void**>(&dw1),
                                        w1h.size() * sizeof(SwizzlePanel16))) ||
        probe_check("malloc", hipMalloc(reinterpret_cast<void**>(&dw2),
                                        w2h.size() * sizeof(SwizzlePanel16))) ||
        probe_check("malloc", hipMalloc(reinterpret_cast<void**>(&dx), xh.size() * 4u)) ||
        probe_check("malloc", hipMalloc(reinterpret_cast<void**>(&dids), ids.size() * 4u)) ||
        probe_check("malloc", hipMalloc(reinterpret_cast<void**>(&dwts), wts.size() * 4u)) ||
        probe_check("malloc", hipMalloc(reinterpret_cast<void**>(&dtable), sizeof(CompactRouteTable))) ||
        probe_check("malloc", hipMalloc(reinterpret_cast<void**>(&dcount), 4u)) ||
        probe_check("malloc", hipMalloc(reinterpret_cast<void**>(&derr), 4u)) ||
        probe_check("malloc", hipMalloc(reinterpret_cast<void**>(&dmid), ref.mid.size() * 4u)) ||
        probe_check("malloc", hipMalloc(reinterpret_cast<void**>(&dslot), ref.slot.size() * 4u)) ||
        probe_check("malloc", hipMalloc(reinterpret_cast<void**>(&dout), ref.out.size() * 4u)))
        return 4;
    if (probe_check("copy", hipMemcpy(dw1, w1h.data(), w1h.size() * sizeof(SwizzlePanel16),
                                      hipMemcpyHostToDevice)) ||
        probe_check("copy", hipMemcpy(dw2, w2h.data(), w2h.size() * sizeof(SwizzlePanel16),
                                      hipMemcpyHostToDevice)) ||
        probe_check("copy", hipMemcpy(dx, xh.data(), xh.size() * 4u, hipMemcpyHostToDevice)) ||
        probe_check("copy", hipMemcpy(dids, ids.data(), ids.size() * 4u, hipMemcpyHostToDevice)) ||
        probe_check("copy", hipMemcpy(dwts, wts.data(), wts.size() * 4u, hipMemcpyHostToDevice)) ||
        probe_check("memset", hipMemset(derr, 0, 4u)))
        return 4;

    hipError_t e = hipSuccess;
    e = zeroscan_launch_compact(dids, dtable, dcount, derr, M, top_k, E);
    if (e == hipSuccess) e = zeroscan_launch_w1(dx, dw1, dtable, dmid, derr, M, N_w1, K_w1,
                                                top_k, E, U, kClampScale);
    if (e == hipSuccess) e = zeroscan_launch_w2(dmid, dw2, dtable, dslot, derr, M, N_w2,
                                                N_w1, top_k, E, U);
    if (e == hipSuccess) e = zeroscan_launch_combine(dslot, dids, dwts, dout, derr, M, N_w2,
                                                     top_k, E);
    if (probe_check("launch", e) || probe_check("sync", hipDeviceSynchronize())) return 4;

    CompactRouteTable table_d{};
    uint32_t count_d = 0u, err_d = 0u;
    std::vector<float> mid_d(ref.mid.size()), slot_d(ref.slot.size()), out_d(ref.out.size());
    if (probe_check("copy", hipMemcpy(&table_d, dtable, sizeof(table_d), hipMemcpyDeviceToHost)) ||
        probe_check("copy", hipMemcpy(&count_d, dcount, 4u, hipMemcpyDeviceToHost)) ||
        probe_check("copy", hipMemcpy(&err_d, derr, 4u, hipMemcpyDeviceToHost)) ||
        probe_check("copy", hipMemcpy(mid_d.data(), dmid, mid_d.size() * 4u, hipMemcpyDeviceToHost)) ||
        probe_check("copy", hipMemcpy(slot_d.data(), dslot, slot_d.size() * 4u, hipMemcpyDeviceToHost)) ||
        probe_check("copy", hipMemcpy(out_d.data(), dout, out_d.size() * 4u, hipMemcpyDeviceToHost)))
        return 4;

    const int d_table = std::memcmp(&table_d, &ref.table, sizeof(table_d)) == 0 ? 0 : 1;
    const int d_mid = probe_bitdiff(mid_d, ref.mid);
    const int d_slot = probe_bitdiff(slot_d, ref.slot);
    const int d_out = probe_bitdiff(out_d, ref.out);
    const uint64_t fnv_h = probe_fnv64(ref.out.data(), ref.out.size() * 4u);
    const uint64_t fnv_d = probe_fnv64(out_d.data(), out_d.size() * 4u);
    const bool ok = (count_d == U && err_d == 0u && ref.err == 0u && d_table == 0 &&
                     d_mid == 0 && d_slot == 0 && d_out == 0 && fnv_h == fnv_d);
    std::printf("ZSCAN_PROBE U=%u count=%u err_d=%u err_h=%u table_diff=%d mid_diff=%d "
                "slot_diff=%d out_diff=%d fnv_h=%016llx fnv_d=%016llx verdict=%s\n",
                U, count_d, err_d, ref.err, d_table, d_mid, d_slot, d_out,
                static_cast<unsigned long long>(fnv_h),
                static_cast<unsigned long long>(fnv_d), ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
#endif  // ZEROSCAN_BUILD_PROBE
