#pragma once
// Minimal host-side mock of the HIP runtime for syntax-only checks.
// Never executes GPU code and never links against a GPU driver.

#include <cmath>
#include <cstddef>
#include <cstdint>

#define __host__
#define __device__
#define __global__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __shared__ static

struct dim3 {
    unsigned int x;
    unsigned int y;
    unsigned int z;
    constexpr dim3(unsigned int x_ = 1u, unsigned int y_ = 1u,
                   unsigned int z_ = 1u)
        : x(x_), y(y_), z(z_) {}
};

struct alignas(16) uint4 {
    unsigned int x;
    unsigned int y;
    unsigned int z;
    unsigned int w;
};

struct alignas(16) float4 {
    float x;
    float y;
    float z;
    float w;
};

inline dim3 threadIdx{0u, 0u, 0u};
inline dim3 blockIdx{0u, 0u, 0u};
inline dim3 blockDim{1u, 1u, 1u};
inline dim3 gridDim{1u, 1u, 1u};

enum hipError_t {
    hipSuccess = 0,
    hipErrorInvalidValue = 1,
    hipErrorOutOfMemory = 2,
    hipErrorUnknown = 3
};

enum hipMemcpyKind {
    hipMemcpyHostToHost = 0,
    hipMemcpyHostToDevice = 1,
    hipMemcpyDeviceToHost = 2,
    hipMemcpyDeviceToDevice = 3
};

typedef void* hipStream_t;
typedef void* hipEvent_t;

struct hipDeviceProp_t {
    char gcnArchName[256];
    int warpSize;
};

inline const char* hipGetErrorString(hipError_t e) {
    switch (e) {
        case hipSuccess:
            return "hipSuccess";
        case hipErrorInvalidValue:
            return "hipErrorInvalidValue";
        case hipErrorOutOfMemory:
            return "hipErrorOutOfMemory";
        default:
            return "hipErrorUnknown";
    }
}

inline hipError_t hipMalloc(void** p, size_t bytes) {
    (void)bytes;
    if (p != nullptr) *p = nullptr;
    return hipErrorUnknown;
}
inline hipError_t hipFree(void* p) {
    (void)p;
    return hipSuccess;
}
inline hipError_t hipMemcpy(void* dst, const void* src, size_t bytes,
                            hipMemcpyKind kind) {
    (void)dst;
    (void)src;
    (void)bytes;
    (void)kind;
    return hipErrorUnknown;
}
inline hipError_t hipMemset(void* dst, int value, size_t bytes) {
    (void)dst;
    (void)value;
    (void)bytes;
    return hipErrorUnknown;
}
inline hipError_t hipGetDeviceCount(int* count) {
    if (count != nullptr) *count = 0;
    return hipErrorUnknown;
}
inline hipError_t hipGetDeviceProperties(hipDeviceProp_t* prop, int device) {
    (void)device;
    if (prop != nullptr) {
        for (size_t i = 0; i < sizeof(prop->gcnArchName); ++i)
            prop->gcnArchName[i] = '\0';
        prop->warpSize = 32;
    }
    return hipErrorUnknown;
}
inline hipError_t hipSetDevice(int device) {
    (void)device;
    return hipSuccess;
}
inline hipError_t hipGetLastError() { return hipSuccess; }
inline hipError_t hipDeviceSynchronize() { return hipSuccess; }
inline hipError_t hipEventCreate(hipEvent_t* event) {
    if (event != nullptr) *event = nullptr;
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
inline hipError_t hipEventElapsedTime(float* ms, hipEvent_t start,
                                      hipEvent_t stop) {
    (void)start;
    (void)stop;
    if (ms != nullptr) *ms = 0.0f;
    return hipSuccess;
}
inline hipError_t hipEventDestroy(hipEvent_t event) {
    (void)event;
    return hipSuccess;
}

inline float __fmaf_rn(float a, float b, float c) { return std::fma(a, b, c); }
inline float __fadd_rn(float a, float b) { return a + b; }
inline float __fmul_rn(float a, float b) { return a * b; }
inline unsigned int __ballot(int pred) { return pred ? 0xFFFFFFFFu : 0u; }
inline unsigned int __popc(unsigned int x) {
    return static_cast<unsigned int>(__builtin_popcount(x));
}
inline unsigned int atomicOr(unsigned int* address, unsigned int value) {
    const unsigned int old = *address;
    *address = old | value;
    return old;
}

#define HIP_KERNEL_NAME(...) __VA_ARGS__

// Type-check kernel arguments without invoking anything.
#define hipLaunchKernelGGL(kernelName, grid, block, sharedMem, stream, ...) \
    do {                                                                    \
        if (false) {                                                        \
            (void)(kernelName(__VA_ARGS__));                                \
            (void)(grid);                                                   \
            (void)(block);                                                  \
            (void)(sharedMem);                                              \
            (void)(stream);                                                 \
        }                                                                   \
    } while (0)
