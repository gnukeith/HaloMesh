// Saturated uint4 + Split-K v2 BF16 squared-ReLU fixed-trunk W2 kernels for
// gfx1151 (RDNA 3.5, wave32).
//
// Grid layout for dense and gated projections:
//   grid  = (ceil_div(N / 256, 4), kSplits, 1)
//   block = 128 threads = 4 waves
//   wave w handles row tile blockIdx.x * 4 + w (256 output rows);
//   lane l owns rows tile * 256 + 8*l .. +7, loaded as one aligned 16 B uint4
//   per active neuron k: 32 lanes x 16 B = 512 contiguous bytes (100% useful).
//   kSplits = 16 fixed splits, each split walks [s*K/16, (s+1)*K/16) ascending.
//   Two consecutive neurons are prefetched per iteration to keep two 512 B
//   requests in flight while preserving ascending-k FMA order.
//
// Dense and gated kernels write partials [s][t][n]; the reduction kernel
// combines them in the fixed balanced Split-K tree order from the spec.
// The gated kernel replays the whole lane group densely over the split when
// any gated partial accumulator is -0.0 or NaN, guaranteeing bit parity with
// dense for signed zeros, subnormals, NaNs, infinities and zero weights/inputs.
//
// Build on the dev machine (never on compute nodes):
//   hipcc -O3 -DNDEBUG -std=c++20 -Wall -Wextra -Werror -ffp-contract=off \
//     -fno-fast-math -fno-gpu-flush-denormals-to-zero \
//     -Xclang -fdenormal-fp-math-f32=ieee -mno-wavefrontsize64 \
//     --offload-arch=gfx1151 -I. -c bf16_relu2_w2_v2_gfx1151.hip -o w2v2.o

#include <hip/hip_runtime.h>

#include "bf16_relu2_w2_v2_spec.hpp"

namespace w2v2 {

#if defined(__HIP_DEVICE_COMPILE__)
#if !defined(__gfx1151__)
#error "bf16_relu2_w2_v2 requires gfx1151"
#endif
#if defined(__AMDGCN_WAVEFRONT_SIZE__) && (__AMDGCN_WAVEFRONT_SIZE__ != 32)
#error "bf16_relu2_w2_v2 requires wave32 (-mno-wavefrontsize64)"
#endif
#endif

__device__ __forceinline__ bool wave32_ok_dev() {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    return __builtin_amdgcn_wavefrontsize() == 32;
#else
    return true;
#endif
}

__device__ __forceinline__ void flag_error_dev(uint32_t* d_err, uint32_t bits) {
    if (d_err != nullptr && bits != kErrNone && ptr_aligned(d_err, 4u))
        atomicOr(d_err, bits);
}

#if defined(__HIP_DEVICE_COMPILE__)
using w2v2_u32x4 = unsigned int __attribute__((ext_vector_type(4)));
#endif

// Streaming 16 B weight load. On device, use the nontemporal builtin on a
// native 4x32 vector when available so the one-pass weight stream does not
// displace the small activation/list working set; fall back to a plain
// aligned uint4 load otherwise.
__device__ __forceinline__ uint4 load_weight_u4(
    const uint16_t* __restrict__ w_col, size_t elem_offset) {
    const uint4* p = reinterpret_cast<const uint4*>(w_col + elem_offset);
#if defined(__HIP_DEVICE_COMPILE__)
#if defined(__has_builtin)
#if __has_builtin(__builtin_nontemporal_load)
    const w2v2_u32x4 vec =
        __builtin_nontemporal_load(reinterpret_cast<const w2v2_u32x4*>(p));
    uint4 out;
    out.x = vec.x;
    out.y = vec.y;
    out.z = vec.z;
    out.w = vec.w;
    return out;
#else
    return *p;
#endif
#else
    return *p;
#endif
#else
    return *p;
#endif
}

template <uint32_t T, uint32_t RP>
__device__ __forceinline__ void apply_pair_u4(uint32_t packed,
                                              const float (&xv)[T],
                                              float (&acc)[T][8]) {
    const float w0 = bits_to_f32(packed << 16);
    const float w1 = bits_to_f32(packed & 0xFFFF0000u);
#pragma unroll
    for (uint32_t t = 0u; t < T; ++t) {
        acc[t][RP * 2u] = w2v2_fma(w0, xv[t], acc[t][RP * 2u]);
        acc[t][RP * 2u + 1u] = w2v2_fma(w1, xv[t], acc[t][RP * 2u + 1u]);
    }
}

template <uint32_t T>
__device__ __forceinline__ void apply_u4(const uint4& v,
                                         const float* __restrict__ x,
                                         uint32_t x_stride, uint32_t k,
                                         float (&acc)[T][8]) {
    float xv[T];
#pragma unroll
    for (uint32_t t = 0u; t < T; ++t) xv[t] = x[t * x_stride + k];
    apply_pair_u4<T, 0u>(v.x, xv, acc);
    apply_pair_u4<T, 1u>(v.y, xv, acc);
    apply_pair_u4<T, 2u>(v.z, xv, acc);
    apply_pair_u4<T, 3u>(v.w, xv, acc);
}

__device__ __forceinline__ void store_acc8(float* dst, const float (&a)[8]) {
    float4* p = reinterpret_cast<float4*>(dst);
    float4 lo;
    lo.x = a[0];
    lo.y = a[1];
    lo.z = a[2];
    lo.w = a[3];
    float4 hi;
    hi.x = a[4];
    hi.y = a[5];
    hi.z = a[6];
    hi.w = a[7];
    p[0] = lo;
    p[1] = hi;
}

template <uint32_t T, uint32_t S>
__launch_bounds__(128)
__global__ void bf16_relu2_w2_v2_dense_kernel(
    const uint16_t* __restrict__ w_col, const float* __restrict__ x,
    float* __restrict__ partial, uint32_t N, uint32_t K,
    uint32_t* __restrict__ d_err) {
    static_assert(T >= 1u && T <= 4u, "T");
    static_assert(S >= 1u && (S & (S - 1u)) == 0u, "S");
    const uint32_t tid = threadIdx.x;
    const uint32_t row_tiles = (N % kWaveRows == 0u) ? (N / kWaveRows) : 0u;
    const uint32_t expected_gx = ceil_div_u32(row_tiles, kBlockWaves);
    uint32_t err = kErrNone;
    if (!valid_shape(N, K) || !valid_splits(K, S)) err |= kErrShape;
    if (blockDim.x != kBlockThreads || blockDim.y != 1u || blockDim.z != 1u ||
        gridDim.x != expected_gx || gridDim.y != S || gridDim.z != 1u)
        err |= kErrLaunch;
    if (!ptr_aligned(w_col, 16u) || !ptr_aligned(x, 4u) ||
        !ptr_aligned(partial, 16u) || !ptr_aligned(d_err, 4u))
        err |= kErrAlign;
    if (!wave32_ok_dev()) err |= kErrWave32;
    if (err != kErrNone) {
        if (blockIdx.x == 0u && blockIdx.y == 0u && blockIdx.z == 0u &&
            tid == 0u)
            flag_error_dev(d_err, err);
        return;
    }
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t tile = blockIdx.x * kBlockWaves + wave;
    if (tile >= row_tiles) return;
    const uint32_t split = blockIdx.y;
    const uint32_t row0 = tile * kWaveRows + lane * kRowsPerLane;
    const uint32_t len = split_len(K, S);
    const uint32_t k0 = split_begin(K, S, split);
    const uint32_t k1 = k0 + len;

    float acc[T][8];
#pragma unroll
    for (uint32_t t = 0u; t < T; ++t)
#pragma unroll
        for (uint32_t r = 0u; r < 8u; ++r) acc[t][r] = 0.0f;

    uint32_t k = k0;
#pragma unroll 1
    for (; k + 1u < k1; k += 2u) {
        const uint4 v0 = load_weight_u4(w_col, size_t(k) * N + row0);
        const uint4 v1 = load_weight_u4(w_col, size_t(k + 1u) * N + row0);
        apply_u4<T>(v0, x, K, k, acc);
        apply_u4<T>(v1, x, K, k + 1u, acc);
    }
    if (k < k1) {
        const uint4 v0 = load_weight_u4(w_col, size_t(k) * N + row0);
        apply_u4<T>(v0, x, K, k, acc);
    }

#pragma unroll
    for (uint32_t t = 0u; t < T; ++t)
        store_acc8(partial + (size_t(split) * T + t) * N + row0, acc[t]);
}

__device__ __forceinline__ uint32_t lower_bound_k_dev(
    const uint32_t* __restrict__ list, uint32_t count, uint32_t key) {
    uint32_t lo = 0u;
    uint32_t hi = count;
    for (uint32_t step = 0u; step < 16u && lo < hi; ++step) {
        const uint32_t mid = lo + ((hi - lo) >> 1);
        const uint32_t k = entry_k(list[mid]);
        if (k < key)
            lo = mid + 1u;
        else
            hi = mid;
    }
    return lo;
}

template <uint32_t T, uint32_t S>
__launch_bounds__(128)
__global__ void bf16_relu2_w2_v2_gated_kernel(
    const uint16_t* __restrict__ w_col, const float* __restrict__ x,
    const uint32_t* __restrict__ list, const uint32_t* __restrict__ count_ptr,
    float* __restrict__ partial, uint32_t N, uint32_t K,
    uint32_t* __restrict__ d_err) {
    static_assert(T >= 1u && T <= 4u, "T");
    static_assert(S >= 1u && (S & (S - 1u)) == 0u, "S");
    const uint32_t tid = threadIdx.x;
    const uint32_t row_tiles = (N % kWaveRows == 0u) ? (N / kWaveRows) : 0u;
    const uint32_t expected_gx = ceil_div_u32(row_tiles, kBlockWaves);
    uint32_t err = kErrNone;
    if (!valid_shape(N, K) || !valid_splits(K, S)) err |= kErrShape;
    if (blockDim.x != kBlockThreads || blockDim.y != 1u || blockDim.z != 1u ||
        gridDim.x != expected_gx || gridDim.y != S || gridDim.z != 1u)
        err |= kErrLaunch;
    if (!ptr_aligned(w_col, 16u) || !ptr_aligned(x, 4u) ||
        !ptr_aligned(list, 4u) || !ptr_aligned(count_ptr, 4u) ||
        !ptr_aligned(partial, 16u) || !ptr_aligned(d_err, 4u))
        err |= kErrAlign;
    if (!wave32_ok_dev()) err |= kErrWave32;
    if (err != kErrNone) {
        if (blockIdx.x == 0u && blockIdx.y == 0u && blockIdx.z == 0u &&
            tid == 0u)
            flag_error_dev(d_err, err);
        return;
    }
    const uint32_t count = *count_ptr;
    if (count > K) {
        if (blockIdx.x == 0u && blockIdx.y == 0u && blockIdx.z == 0u &&
            tid == 0u)
            flag_error_dev(d_err, kErrList);
        return;
    }
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t tile = blockIdx.x * kBlockWaves + wave;
    if (tile >= row_tiles) return;
    const uint32_t split = blockIdx.y;
    const uint32_t row0 = tile * kWaveRows + lane * kRowsPerLane;
    const uint32_t len = split_len(K, S);
    const uint32_t k0 = split_begin(K, S, split);
    const uint32_t k1 = k0 + len;
    const uint32_t lo = lower_bound_k_dev(list, count, k0);
    const uint32_t hi = lower_bound_k_dev(list, count, k1);

    float acc[T][8];
#pragma unroll
    for (uint32_t t = 0u; t < T; ++t)
#pragma unroll
        for (uint32_t r = 0u; r < 8u; ++r) acc[t][r] = 0.0f;

    uint32_t i = lo;
#pragma unroll 1
    for (; i + 1u < hi; i += 2u) {
        const uint32_t ka = entry_k(list[i]);
        const uint32_t kb = entry_k(list[i + 1u]);
        const uint4 va = load_weight_u4(w_col, size_t(ka) * N + row0);
        const uint4 vb = load_weight_u4(w_col, size_t(kb) * N + row0);
        apply_u4<T>(va, x, K, ka, acc);
        apply_u4<T>(vb, x, K, kb, acc);
    }
    if (i < hi) {
        const uint32_t ka = entry_k(list[i]);
        const uint4 va = load_weight_u4(w_col, size_t(ka) * N + row0);
        apply_u4<T>(va, x, K, ka, acc);
    }

    bool replay = false;
#pragma unroll
    for (uint32_t t = 0u; t < T; ++t)
#pragma unroll
        for (uint32_t r = 0u; r < 8u; ++r)
            replay |= needs_dense_replay_f32(acc[t][r]);
    if (replay) {
#pragma unroll
        for (uint32_t t = 0u; t < T; ++t)
#pragma unroll
            for (uint32_t r = 0u; r < 8u; ++r) acc[t][r] = 0.0f;
#pragma unroll 1
        for (uint32_t k = k0; k < k1; ++k) {
            const uint4 v = load_weight_u4(w_col, size_t(k) * N + row0);
            apply_u4<T>(v, x, K, k, acc);
        }
    }

#pragma unroll
    for (uint32_t t = 0u; t < T; ++t)
        store_acc8(partial + (size_t(split) * T + t) * N + row0, acc[t]);
}

template <uint32_t T>
__launch_bounds__(32)
__global__ void bf16_relu2_w2_v2_build_active_kernel(
    const float* __restrict__ x, const uint32_t* __restrict__ force_bits,
    uint32_t K, uint32_t* __restrict__ list, uint32_t* __restrict__ count_ptr,
    uint32_t* __restrict__ d_err) {
    static_assert(T >= 1u && T <= 4u, "T");
    const uint32_t tid = threadIdx.x;
    uint32_t err = kErrNone;
    if (!valid_k(K)) err |= kErrShape;
    if (blockDim.x != kLanes || blockDim.y != 1u || blockDim.z != 1u ||
        gridDim.x != 1u || gridDim.y != 1u || gridDim.z != 1u)
        err |= kErrLaunch;
    if (!ptr_aligned(x, 4u) || !ptr_aligned(force_bits, 4u) ||
        !ptr_aligned(list, 4u) || !ptr_aligned(count_ptr, 4u) ||
        !ptr_aligned(d_err, 4u))
        err |= kErrAlign;
    if (!wave32_ok_dev()) err |= kErrWave32;
    if (err != kErrNone) {
        if (blockIdx.x == 0u && blockIdx.y == 0u && blockIdx.z == 0u &&
            tid == 0u)
            flag_error_dev(d_err, err);
        return;
    }
    const uint32_t lane = tid;
    const uint32_t lane_mask = (1u << lane) - 1u;
    const uint32_t full_mask = (1u << T) - 1u;
    uint32_t base = 0u;
#pragma unroll 1
    for (uint32_t k0 = 0u; k0 < K; k0 += 128u) {
        uint32_t masks[4];
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t k = k0 + j * 32u + lane;
            uint32_t mask = force_bit_set(force_bits, k) ? full_mask : 0u;
#pragma unroll
            for (uint32_t t = 0u; t < T; ++t)
                if (f32_to_bits(x[t * K + k]) != 0u) mask |= 1u << t;
            masks[j] = mask;
        }
        uint32_t offset = base;
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t live = __ballot(masks[j] != 0u);
            const uint32_t below = __popc(live & lane_mask);
            if (masks[j] != 0u) {
                const uint32_t k = k0 + j * 32u + lane;
                list[offset + below] = active_entry(k, masks[j]);
            }
            offset += __popc(live);
        }
        base = offset;
    }
    if (lane == 0u) *count_ptr = base;
}

template <uint32_t T, uint32_t S>
__launch_bounds__(128)
__global__ void bf16_relu2_w2_v2_reduce_kernel(
    const float* __restrict__ partial, float* __restrict__ y, uint32_t N,
    uint32_t* __restrict__ d_err) {
    static_assert(T >= 1u && T <= 4u, "T");
    static_assert(S >= 1u && (S & (S - 1u)) == 0u, "S");
    const uint32_t tid = threadIdx.x;
    const uint32_t expected_gx =
        valid_n(N) ? ceil_div_u32(N, kReductionThreads) : 0u;
    uint32_t err = kErrNone;
    if (!valid_n(N)) err |= kErrShape;
    if (blockDim.x != kReductionThreads || blockDim.y != 1u ||
        blockDim.z != 1u || gridDim.x != expected_gx || gridDim.y != T ||
        gridDim.z != 1u)
        err |= kErrLaunch;
    if (!ptr_aligned(partial, 16u) || !ptr_aligned(y, 4u) ||
        !ptr_aligned(d_err, 4u))
        err |= kErrAlign;
    if (!wave32_ok_dev()) err |= kErrWave32;
    if (err != kErrNone) {
        if (blockIdx.x == 0u && blockIdx.y == 0u && blockIdx.z == 0u &&
            tid == 0u)
            flag_error_dev(d_err, err);
        return;
    }
    const uint32_t row = blockIdx.x * kReductionThreads + tid;
    if (row >= N) return;
    const uint32_t t = blockIdx.y;
    const size_t stride = size_t(T) * N;
    const float value =
        splitk_reduce_tree<S>(partial + size_t(t) * N + row, stride);
    y[size_t(t) * N + row] = value;
}

// ---------------------------------------------------------------------------
// Host launch helpers.
// ---------------------------------------------------------------------------
template <uint32_t T, uint32_t S>
inline hipError_t launch_dense_t(const uint16_t* w_col, const float* x,
                                 float* partial, uint32_t N, uint32_t K,
                                 uint32_t* d_err,
                                 hipStream_t stream = nullptr) {
    if (!valid_shape(N, K) || !valid_splits(K, S) ||
        !ptr_aligned(w_col, 16u) || !ptr_aligned(x, 4u) ||
        !ptr_aligned(partial, 16u) || !ptr_aligned(d_err, 4u))
        return hipErrorInvalidValue;
    const uint32_t tiles = N / kWaveRows;
    const dim3 grid(ceil_div_u32(tiles, kBlockWaves), S, 1u);
    const dim3 block(kBlockThreads, 1u, 1u);
    hipLaunchKernelGGL(HIP_KERNEL_NAME(bf16_relu2_w2_v2_dense_kernel<T, S>),
                       grid, block, 0u, stream, w_col, x, partial, N, K, d_err);
    return hipGetLastError();
}

template <uint32_t T, uint32_t S>
inline hipError_t launch_gated_t(const uint16_t* w_col, const float* x,
                                 const uint32_t* list, const uint32_t* count_ptr,
                                 float* partial, uint32_t N, uint32_t K,
                                 uint32_t* d_err,
                                 hipStream_t stream = nullptr) {
    if (!valid_shape(N, K) || !valid_splits(K, S) ||
        !ptr_aligned(w_col, 16u) || !ptr_aligned(x, 4u) ||
        !ptr_aligned(list, 4u) || !ptr_aligned(count_ptr, 4u) ||
        !ptr_aligned(partial, 16u) || !ptr_aligned(d_err, 4u))
        return hipErrorInvalidValue;
    const uint32_t tiles = N / kWaveRows;
    const dim3 grid(ceil_div_u32(tiles, kBlockWaves), S, 1u);
    const dim3 block(kBlockThreads, 1u, 1u);
    hipLaunchKernelGGL(HIP_KERNEL_NAME(bf16_relu2_w2_v2_gated_kernel<T, S>),
                       grid, block, 0u, stream, w_col, x, list, count_ptr,
                       partial, N, K, d_err);
    return hipGetLastError();
}

template <uint32_t T>
inline hipError_t launch_build_active_t(const float* x,
                                        const uint32_t* force_bits, uint32_t K,
                                        uint32_t* list, uint32_t* count_ptr,
                                        uint32_t* d_err,
                                        hipStream_t stream = nullptr) {
    if (!valid_k(K) || !ptr_aligned(x, 4u) || !ptr_aligned(force_bits, 4u) ||
        !ptr_aligned(list, 4u) || !ptr_aligned(count_ptr, 4u) ||
        !ptr_aligned(d_err, 4u))
        return hipErrorInvalidValue;
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(bf16_relu2_w2_v2_build_active_kernel<T>),
        dim3(1u, 1u, 1u), dim3(kLanes, 1u, 1u), 0u, stream, x, force_bits, K,
        list, count_ptr, d_err);
    return hipGetLastError();
}

template <uint32_t T, uint32_t S>
inline hipError_t launch_reduce_t(const float* partial, float* y, uint32_t N,
                                  uint32_t* d_err,
                                  hipStream_t stream = nullptr) {
    if (!valid_n(N) || !ptr_aligned(partial, 16u) || !ptr_aligned(y, 4u) ||
        !ptr_aligned(d_err, 4u))
        return hipErrorInvalidValue;
    const dim3 grid(ceil_div_u32(N, kReductionThreads), T, 1u);
    const dim3 block(kReductionThreads, 1u, 1u);
    hipLaunchKernelGGL(HIP_KERNEL_NAME(bf16_relu2_w2_v2_reduce_kernel<T, S>),
                       grid, block, 0u, stream, partial, y, N, d_err);
    return hipGetLastError();
}

inline hipError_t launch_build_active(uint32_t T, const float* x,
                                      const uint32_t* force_bits, uint32_t K,
                                      uint32_t* list, uint32_t* count_ptr,
                                      uint32_t* d_err,
                                      hipStream_t stream = nullptr) {
    switch (T) {
        case 1u:
            return launch_build_active_t<1u>(x, force_bits, K, list, count_ptr,
                                             d_err, stream);
        case 2u:
            return launch_build_active_t<2u>(x, force_bits, K, list, count_ptr,
                                             d_err, stream);
        case 3u:
            return launch_build_active_t<3u>(x, force_bits, K, list, count_ptr,
                                             d_err, stream);
        case 4u:
            return launch_build_active_t<4u>(x, force_bits, K, list, count_ptr,
                                             d_err, stream);
        default:
            return hipErrorInvalidValue;
    }
}

inline hipError_t launch_dense(uint32_t T, const uint16_t* w_col,
                               const float* x, float* partial, uint32_t N,
                               uint32_t K, uint32_t* d_err,
                               hipStream_t stream = nullptr) {
    switch (T) {
        case 1u:
            return launch_dense_t<1u, kSplits>(w_col, x, partial, N, K, d_err,
                                               stream);
        case 2u:
            return launch_dense_t<2u, kSplits>(w_col, x, partial, N, K, d_err,
                                               stream);
        case 3u:
            return launch_dense_t<3u, kSplits>(w_col, x, partial, N, K, d_err,
                                               stream);
        case 4u:
            return launch_dense_t<4u, kSplits>(w_col, x, partial, N, K, d_err,
                                               stream);
        default:
            return hipErrorInvalidValue;
    }
}

inline hipError_t launch_gated(uint32_t T, const uint16_t* w_col,
                               const float* x, const uint32_t* list,
                               const uint32_t* count_ptr, float* partial,
                               uint32_t N, uint32_t K, uint32_t* d_err,
                               hipStream_t stream = nullptr) {
    switch (T) {
        case 1u:
            return launch_gated_t<1u, kSplits>(w_col, x, list, count_ptr,
                                               partial, N, K, d_err, stream);
        case 2u:
            return launch_gated_t<2u, kSplits>(w_col, x, list, count_ptr,
                                               partial, N, K, d_err, stream);
        case 3u:
            return launch_gated_t<3u, kSplits>(w_col, x, list, count_ptr,
                                               partial, N, K, d_err, stream);
        case 4u:
            return launch_gated_t<4u, kSplits>(w_col, x, list, count_ptr,
                                               partial, N, K, d_err, stream);
        default:
            return hipErrorInvalidValue;
    }
}

inline hipError_t launch_reduce(uint32_t T, const float* partial, float* y,
                                uint32_t N, uint32_t* d_err,
                                hipStream_t stream = nullptr) {
    switch (T) {
        case 1u:
            return launch_reduce_t<1u, kSplits>(partial, y, N, d_err, stream);
        case 2u:
            return launch_reduce_t<2u, kSplits>(partial, y, N, d_err, stream);
        case 3u:
            return launch_reduce_t<3u, kSplits>(partial, y, N, d_err, stream);
        case 4u:
            return launch_reduce_t<4u, kSplits>(partial, y, N, d_err, stream);
        default:
            return hipErrorInvalidValue;
    }
}

}  // namespace w2v2
