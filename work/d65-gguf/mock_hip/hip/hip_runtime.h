#pragma once
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

// Minimal host-only HIP stub: type-checks gfx/bench source and runs the
// driver with no-op launches (poison/leak/budget checks still execute).

#ifndef __host__
#define __host__
#endif
#ifndef __device__
#define __device__
#endif
#ifndef __global__
#define __global__
#endif
#ifndef __forceinline__
#define __forceinline__ inline __attribute__((always_inline))
#endif
#ifndef __launch_bounds__
#define __launch_bounds__(x)
#endif
#ifndef __shared__
#define __shared__ static
#endif
#ifndef __align__
#define __align__(n) __attribute__((aligned(n)))
#endif

struct uint2 { unsigned int x, y; };
struct uint4 { unsigned int x, y, z, w; };
struct float4 { float x, y, z, w; };
inline uint2 make_uint2(unsigned int x, unsigned int y) { return uint2{x, y}; }

struct Dim3 {
    unsigned int x, y, z;
    Dim3(unsigned int a = 1, unsigned int b = 1, unsigned int c = 1)
        : x(a), y(b), z(c) {}
};
using dim3 = Dim3;
struct ThreadIdxT { unsigned int x, y, z; };
inline ThreadIdxT threadIdx{}, blockIdx{};
inline Dim3 blockDim{256, 1, 1}, gridDim{1, 1, 1};

using hipError_t = int;
inline constexpr hipError_t hipSuccess = 0;
inline constexpr hipError_t hipErrorInvalidValue = 1;
using hipStream_t = void*;
using hipEvent_t = void*;
inline constexpr int hipMemcpyHostToDevice = 1;
inline constexpr int hipMemcpyDeviceToHost = 2;
inline constexpr unsigned int __CLK_LOCAL_MEM_FENCE = 1;

inline void __syncthreads() {}
inline void __work_group_barrier(unsigned int) {}
inline bool __any(int v) { return v != 0; }
inline uint32_t atomicOr(uint32_t* p, uint32_t v) { return *p |= v; }
inline uint32_t atomicXor(uint32_t* p, uint32_t v) { return *p ^= v; }

inline float __fmul_rn(float a, float b) { return a * b; }
inline float __fadd_rn(float a, float b) { return a + b; }
inline float __fsub_rn(float a, float b) { return a - b; }
inline float __fmaf_rn(float a, float b, float c) { return std::fmaf(a, b, c); }
inline float __fdiv_rn(float a, float b) { return a / b; }

inline const char* hipGetErrorString(hipError_t) { return "mock"; }
inline hipError_t hipMalloc(void** p, size_t n) {
    *p = std::malloc(n);
    return *p != nullptr ? hipSuccess : hipErrorInvalidValue;
}
inline hipError_t hipFree(void* p) {
    std::free(p);
    return hipSuccess;
}
inline hipError_t hipMemcpy(void* dst, const void* src, size_t n, int) {
    std::memcpy(dst, src, n);
    return hipSuccess;
}
inline hipError_t hipMemset(void* dst, int v, size_t n) {
    std::memset(dst, v, n);
    return hipSuccess;
}
inline hipError_t hipMemsetAsync(void* dst, int v, size_t n, hipStream_t) {
    std::memset(dst, v, n);
    return hipSuccess;
}
inline hipError_t hipDeviceSynchronize() { return hipSuccess; }
inline hipError_t hipGetLastError() { return hipSuccess; }
inline hipError_t hipEventCreate(hipEvent_t* e) {
    *e = reinterpret_cast<hipEvent_t>(1);
    return hipSuccess;
}
inline hipError_t hipEventDestroy(hipEvent_t) { return hipSuccess; }
inline hipError_t hipEventRecord(hipEvent_t, hipStream_t) { return hipSuccess; }
inline hipError_t hipEventSynchronize(hipEvent_t) { return hipSuccess; }
inline hipError_t hipEventElapsedTime(float* ms, hipEvent_t, hipEvent_t) {
    *ms = 0.0f;
    return hipSuccess;
}

#define hipLaunchKernelGGL(kernel, grid, block, shmem, stream, ...) \
    do {                                                            \
        (void)(grid);                                               \
        (void)(block);                                              \
        (void)(shmem);                                              \
        (void)(stream);                                             \
        if (false) kernel(__VA_ARGS__);                             \
    } while (0)
