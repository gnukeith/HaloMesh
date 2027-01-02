#pragma once
// Minimal host-only mock of <hip/hip_runtime.h> for compiling the benchmark
// host harness and tests with g++/clang++ -fsyntax-only or unit-test binaries.
// Never used by the device build; real hipcc uses the ROCm header.
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#ifndef __host__
#define __host__
#endif
#ifndef __device__
#define __device__
#endif
#ifndef __global__
#define __global__
#endif
#ifndef __shared__
#define __shared__ static
#endif
#ifndef __forceinline__
#define __forceinline__ inline
#endif
#ifndef __launch_bounds__
#define __launch_bounds__(...)
#endif
#ifndef __align__
#define __align__(n) __attribute__((aligned(n)))
#endif
// ROCm wave attribute: keep it harmless under the host compilers.
#define amdgpu_waves_per_eu(x) unused
// Bench uses clang's native ext_vector_type; GCC uses vector_size bytes.
#if !defined(__clang__) && !defined(ext_vector_type)
#define ext_vector_type(n) vector_size((n) * 4)
#endif
#if defined(__clang__)
#pragma clang diagnostic ignored "-Wunknown-pragmas"
#elif defined(__GNUC__)
#pragma GCC diagnostic ignored "-Wunknown-pragmas"
#endif

struct float4 {
    float x, y, z, w;
};
struct uint4 {
    unsigned int x, y, z, w;
};
using std::fmaxf;
using std::isfinite;

struct dim3 {
    unsigned int x, y, z;
    constexpr dim3(unsigned int ax = 1u, unsigned int ay = 1u, unsigned int az = 1u)
        : x(ax), y(ay), z(az) {}
};

inline constexpr dim3 threadIdx{0u, 0u, 0u};
inline constexpr dim3 blockIdx{0u, 0u, 0u};
inline constexpr dim3 blockDim{256u, 1u, 1u};
inline constexpr dim3 gridDim{1u, 1u, 1u};

using hipError_t = int;
using hipStream_t = void *;
using hipEvent_t = void *;
enum hipMemcpyKind { hipMemcpyHostToDevice = 1, hipMemcpyDeviceToHost = 2 };
inline constexpr int hipSuccess = 0;
inline constexpr int hipErrorInvalidValue = 2;
inline constexpr int hipErrorOutOfMemory = 3;
inline constexpr int hipErrorUnknown = 4;

namespace hip_mock {
inline int fail_malloc = 0;
inline int fail_free = 0;
inline int fail_event_destroy = 0;
inline int fail_stream_destroy = 0;
inline int alloc_calls = 0;
inline int free_calls = 0;
inline void reset() {
    fail_malloc = fail_free = fail_event_destroy = fail_stream_destroy = 0;
    alloc_calls = free_calls = 0;
}
} // namespace hip_mock

template <typename T> inline T min(T a, T b) { return a < b ? a : b; }
template <typename T> inline T max(T a, T b) { return a > b ? a : b; }
inline void __syncthreads() {}
inline unsigned atomicCAS(unsigned *p, unsigned compare, unsigned val) {
    if (*p == compare) *p = val;
    return compare;
}
inline unsigned atomicXor(unsigned *p, unsigned val) {
    const unsigned old = *p;
    *p = old ^ val;
    return old;
}
template <typename T> inline T __shfl(T v, int, int = 32) { return v; }
template <typename T> inline T __shfl_xor(T v, int, int = 32) { return v; }

#define __CLK_LOCAL_MEM_FENCE 1
#define __work_group_barrier(flags) ((void)(flags))
#define __builtin_amdgcn_ds_swizzle(v, sw) ((void)(sw), (v))
#define __builtin_amdgcn_update_dpp(old, v, row_mask, bank_mask, bound_ctrl, fi) \
    ((void)(old), (void)(row_mask), (void)(bank_mask), (void)(bound_ctrl), (void)(fi), (v))
#define __builtin_amdgcn_permlanex16(hi, v, lo_p, hi_p, fi0, fi1) \
    ((void)(hi), (void)(lo_p), (void)(hi_p), (void)(fi0), (void)(fi1), (v))
#define __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(a_sign, a_frag, b_sign, b_frag, acc, cbsz) \
    ((void)(a_sign), (void)(a_frag), (void)(b_sign), (void)(b_frag), (void)(cbsz), (acc))

inline const char *hipGetErrorString(hipError_t) { return "mock HIP error"; }
inline hipError_t hipGetLastError() { return hipSuccess; }
inline hipError_t hipMalloc(void **p, std::size_t nbytes) {
    ++hip_mock::alloc_calls;
#ifdef MOCK_TRAP_ALLOC
    std::fprintf(stderr, "MOCK_HIP_ALLOC_CALLED\n");
    std::abort();
#endif
    if (hip_mock::fail_malloc) {
        *p = nullptr;
        return hipErrorOutOfMemory;
    }
    *p = std::malloc(nbytes ? nbytes : 1);
    return *p ? hipSuccess : hipErrorOutOfMemory;
}
inline hipError_t hipFree(void *p) {
    ++hip_mock::free_calls;
    std::free(p);
    return hip_mock::fail_free ? hipErrorUnknown : hipSuccess;
}
inline hipError_t hipMemcpy(void *dst, const void *src, std::size_t n, hipMemcpyKind) {
    std::memcpy(dst, src, n);
    return hipSuccess;
}
inline hipError_t hipMemsetAsync(void *dst, int value, std::size_t n, hipStream_t) {
    std::memset(dst, value, n);
    return hipSuccess;
}
inline hipError_t hipStreamCreate(hipStream_t *s) {
    *s = reinterpret_cast<void *>(1);
    return hipSuccess;
}
inline hipError_t hipStreamDestroy(hipStream_t) {
    return hip_mock::fail_stream_destroy ? hipErrorUnknown : hipSuccess;
}
inline hipError_t hipStreamSynchronize(hipStream_t) { return hipSuccess; }
inline hipError_t hipEventCreate(hipEvent_t *e) {
    *e = reinterpret_cast<void *>(2);
    return hipSuccess;
}
inline hipError_t hipEventDestroy(hipEvent_t) {
    return hip_mock::fail_event_destroy ? hipErrorUnknown : hipSuccess;
}
inline hipError_t hipEventRecord(hipEvent_t, hipStream_t) { return hipSuccess; }
inline hipError_t hipEventSynchronize(hipEvent_t) { return hipSuccess; }
inline hipError_t hipEventElapsedTime(float *ms, hipEvent_t, hipEvent_t) {
    *ms = 0.25f;
    return hipSuccess;
}
