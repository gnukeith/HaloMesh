#pragma once
// Minimal host-only mock HIP surface for syntax checks without hipcc/GPU.

#include <cmath>
#include <cstddef>
#include <cstdint>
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
#define __launch_bounds__(x)
#endif

struct alignas(16) uint4 {
    uint32_t x, y, z, w;
};

struct alignas(16) float4 {
    float x, y, z, w;
};

struct dim3 {
    uint32_t x, y, z;
    constexpr dim3(uint32_t ax = 1u, uint32_t ay = 1u, uint32_t az = 1u)
        : x(ax), y(ay), z(az) {}
};

inline thread_local dim3 threadIdx{0u, 0u, 0u};
inline thread_local dim3 blockIdx{0u, 0u, 0u};
inline thread_local dim3 blockDim{1u, 1u, 1u};
inline thread_local dim3 gridDim{1u, 1u, 1u};

inline void __syncthreads() {}

template <typename T>
inline T __shfl_xor(T v, int laneMask, int width = 32) {
    (void)laneMask;
    (void)width;
    return v;
}

inline float __fmul_rn(float a, float b) { return a * b; }
inline float __fadd_rn(float a, float b) { return a + b; }
inline float __fmaf_rn(float a, float b, float c) { return std::fma(a, b, c); }
inline uint32_t atomicOr(uint32_t* p, uint32_t v) {
    *p |= v;
    return *p;
}

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__) && \
    !defined(__builtin_amdgcn_wavefrontsize)
#define __builtin_amdgcn_wavefrontsize() 32
#endif

using hipError_t = int;
inline constexpr hipError_t hipSuccess = 0;
using hipStream_t = void*;
using hipEvent_t = void*;

enum hipMemcpyKind {
    hipMemcpyHostToDevice = 1,
    hipMemcpyDeviceToHost = 2,
};

struct hipDeviceProp_t {
    char gcnArchName[256];
};

inline hipError_t hipGetDeviceCount(int* count) {
    if (count != nullptr) *count = 1;
    return hipSuccess;
}
inline hipError_t hipGetDeviceProperties(hipDeviceProp_t* prop, int device) {
    (void)device;
    if (prop != nullptr) {
        std::memset(prop->gcnArchName, 0, sizeof(prop->gcnArchName));
        std::strncpy(prop->gcnArchName, "gfx1151", sizeof(prop->gcnArchName) - 1u);
    }
    return hipSuccess;
}
inline hipError_t hipSetDevice(int device) {
    (void)device;
    return hipSuccess;
}
inline hipError_t hipMalloc(void** ptr, size_t bytes) {
    (void)bytes;
    if (ptr != nullptr) *ptr = nullptr;
    return hipSuccess;
}
inline hipError_t hipFree(void* ptr) {
    (void)ptr;
    return hipSuccess;
}
inline hipError_t hipMemcpy(void* dst, const void* src, size_t bytes,
                            hipMemcpyKind kind) {
    (void)dst;
    (void)src;
    (void)bytes;
    (void)kind;
    return hipSuccess;
}
inline hipError_t hipMemset(void* dst, int value, size_t bytes) {
    (void)dst;
    (void)value;
    (void)bytes;
    return hipSuccess;
}
inline hipError_t hipDeviceSynchronize() { return hipSuccess; }
inline hipError_t hipGetLastError() { return hipSuccess; }
inline hipError_t hipEventCreate(hipEvent_t* event) {
    if (event != nullptr) *event = nullptr;
    return hipSuccess;
}
inline hipError_t hipEventDestroy(hipEvent_t event) {
    (void)event;
    return hipSuccess;
}
inline hipError_t hipEventRecord(hipEvent_t event, hipStream_t stream) {
    (void)event;
    (void)stream;
    return hipSuccess;
}
inline hipError_t hipEventSynchronize(hipEvent_t event) {
    (void)event;
    return hipSuccess;
}
inline hipError_t hipEventElapsedTime(float* ms, hipEvent_t start, hipEvent_t stop) {
    (void)start;
    (void)stop;
    if (ms != nullptr) *ms = 0.0f;
    return hipSuccess;
}

#define hipLaunchKernelGGL(kernel, grid, block, shared, stream, ...) \
    do {                                                             \
        (void)(grid);                                                \
        (void)(block);                                               \
        (void)(shared);                                              \
        (void)(stream);                                              \
        kernel(__VA_ARGS__);                                         \
    } while (0)
