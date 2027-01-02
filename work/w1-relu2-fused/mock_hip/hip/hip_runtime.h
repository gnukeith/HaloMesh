#pragma once
// Minimal mock HIP runtime for host/device syntax checks without hipcc/GPU.
// Compiled with clang++ -x c++ -fsyntax-only -D__HIPCC__ [-D__HIP_DEVICE_COMPILE__].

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
#ifndef __forceinline__
#define __forceinline__ inline
#endif
#ifndef __global__
#define __global__
#endif
#ifndef __shared__
#define __shared__
#endif
#ifndef __launch_bounds__
#define __launch_bounds__(...)
#endif

struct alignas(16) uint4 {
    uint32_t x;
    uint32_t y;
    uint32_t z;
    uint32_t w;
};

struct alignas(16) float4 {
    float x;
    float y;
    float z;
    float w;
};

struct dim3 {
    unsigned int x;
    unsigned int y;
    unsigned int z;
    constexpr dim3(unsigned int x_ = 1u, unsigned int y_ = 1u,
                   unsigned int z_ = 1u)
        : x(x_), y(y_), z(z_) {}
};

static dim3 threadIdx{0u, 0u, 0u};
static dim3 blockIdx{0u, 0u, 0u};
static dim3 blockDim{1u, 1u, 1u};
static dim3 gridDim{1u, 1u, 1u};

using hipError_t = int;
inline constexpr hipError_t hipSuccess = 0;
inline constexpr hipError_t hipErrorInvalidValue = 1;
inline constexpr hipError_t hipErrorOutOfMemory = 2;
using hipStream_t = void*;
using hipEvent_t = void*;

enum hipMemcpyKind {
    hipMemcpyHostToDevice = 1,
    hipMemcpyDeviceToHost = 2,
    hipMemcpyDeviceToDevice = 3,
    hipMemcpyDefault = 4
};

struct hipDeviceProp_t {
    char gcnArchName[256];
};

inline hipError_t hipMalloc(void** ptr, size_t) {
    if (ptr != nullptr) *ptr = nullptr;
    return hipSuccess;
}
inline hipError_t hipFree(void*) { return hipSuccess; }
inline hipError_t hipMemcpy(void*, const void*, size_t, hipMemcpyKind) {
    return hipSuccess;
}
inline hipError_t hipMemset(void*, int, size_t) { return hipSuccess; }
inline hipError_t hipGetDeviceCount(int* count) {
    if (count != nullptr) *count = 1;
    return hipSuccess;
}
inline hipError_t hipGetDeviceProperties(hipDeviceProp_t* prop, int) {
    if (prop != nullptr) {
        for (size_t i = 0; i < sizeof(prop->gcnArchName); ++i)
            prop->gcnArchName[i] = '\0';
    }
    return hipSuccess;
}
inline hipError_t hipSetDevice(int) { return hipSuccess; }
inline hipError_t hipDeviceSynchronize() { return hipSuccess; }
inline hipError_t hipStreamSynchronize(hipStream_t) { return hipSuccess; }
inline hipError_t hipGetLastError() { return hipSuccess; }
inline hipError_t hipEventCreate(hipEvent_t* ev) {
    if (ev != nullptr) *ev = nullptr;
    return hipSuccess;
}
inline hipError_t hipEventDestroy(hipEvent_t) { return hipSuccess; }
inline hipError_t hipEventRecord(hipEvent_t, hipStream_t) { return hipSuccess; }
inline hipError_t hipEventSynchronize(hipEvent_t) { return hipSuccess; }
inline hipError_t hipEventElapsedTime(float* ms, hipEvent_t, hipEvent_t) {
    if (ms != nullptr) *ms = 0.0f;
    return hipSuccess;
}

// Device intrinsics used by the kernels under syntax-only compilation.
inline float __fmaf_rn(float a, float b, float c) { return std::fmaf(a, b, c); }
inline float __fadd_rn(float a, float b) { return a + b; }
inline float __fsub_rn(float a, float b) { return a - b; }
inline float __fmul_rn(float a, float b) { return a * b; }
inline float __fdiv_rn(float a, float b) { return a / b; }
inline unsigned long long __ballot_sync(unsigned long long mask, int pred) {
    return (pred != 0 ? 1ull : 0ull) & mask;
}
inline unsigned long long __ballot(int pred) { return pred != 0 ? 1ull : 0ull; }
inline int __any(int pred) { return pred != 0 ? 1 : 0; }
inline int __all(int pred) { return pred != 0 ? 1 : 0; }
inline int __shfl(int var, int, int = 32) { return var; }
inline unsigned int __shfl_xor(unsigned int var, int, int = 32) { return var; }
inline int __shfl_xor(int var, int, int = 32) { return var; }
inline unsigned int atomicOr(unsigned int* address, unsigned int val) {
    (void)address;
    (void)val;
    return 0u;
}
inline void __syncthreads() {}

#define hipLaunchKernelGGL(kernel, grid, block, shared, stream, ...)          \
    do {                                                                       \
        (void)(grid);                                                          \
        (void)(block);                                                         \
        (void)(shared);                                                        \
        (void)(stream);                                                        \
        (void)kernel(__VA_ARGS__);                                             \
    } while (0)
