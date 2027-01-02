#pragma once
// Minimal host mock of HIP declarations used for CPU syntax checks.
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <utility>

#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __shared__ static
#define __constant__ const

struct dim3 {
    unsigned x, y, z;
    constexpr dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) noexcept
        : x(x_), y(y_), z(z_) {}
};

struct mock_thread_idx_t {
    unsigned x = 0, y = 0, z = 0;
};

inline thread_local mock_thread_idx_t threadIdx, blockIdx;
inline thread_local dim3 blockDim(1, 1, 1), gridDim(1, 1, 1);

struct mock_warp_size_t {
    constexpr operator int() const noexcept { return 32; }
};
inline constexpr mock_warp_size_t warpSize{};

inline void __syncthreads() {}
inline void __work_group_barrier(unsigned) {}
constexpr unsigned __CLK_LOCAL_MEM_FENCE = 1u;

inline int __popc(unsigned x) { return __builtin_popcount(x); }
inline unsigned long long __ballot(int predicate) { return predicate ? 1ull : 0ull; }

template <class T>
inline T __shfl_up(T value, unsigned, int = 32) {
    return value;
}
template <class T>
inline T __shfl_down(T value, unsigned, int = 32) {
    return value;
}
template <class T>
inline T __shfl_xor(T value, int, int = 32) {
    return value;
}
template <class T>
inline T __shfl(T value, int, int = 32) {
    return value;
}

template <class T>
inline T atomicAdd(T *address, T value) {
    T old = *address;
    *address = static_cast<T>(old + value);
    return old;
}
template <class T>
inline T atomicCAS(T *address, T compare, T value) {
    T old = *address;
    if (old == compare) *address = value;
    return old;
}
template <class T>
inline T atomicOr(T *address, T value) {
    T old = *address;
    *address = static_cast<T>(old | value);
    return old;
}
template <class T>
inline T atomicXor(T *address, T value) {
    T old = *address;
    *address = static_cast<T>(old ^ value);
    return old;
}

typedef enum hipError_t {
    hipSuccess = 0,
    hipErrorInvalidValue = 1,
    hipErrorOutOfMemory = 2,
    hipErrorNotInitialized = 3,
    hipErrorInvalidDevice = 101,
    hipErrorLaunchFailure = 719,
    hipErrorUnknown = 999
} hipError_t;

struct mock_hipStream_t {
    int unused = 0;
};
typedef mock_hipStream_t *hipStream_t;
inline constexpr hipStream_t hipStreamDefault = nullptr;

struct mock_hipEvent_t {
    float elapsed_ms = 0.0f;
};
typedef mock_hipEvent_t *hipEvent_t;

typedef enum hipMemcpyKind {
    hipMemcpyHostToHost = 0,
    hipMemcpyHostToDevice = 1,
    hipMemcpyDeviceToHost = 2,
    hipMemcpyDeviceToDevice = 3,
    hipMemcpyDefault = 4
} hipMemcpyKind;

struct hipDeviceProp_t {
    char name[256] = "mock-gfx1151";
    int multiProcessorCount = 20;
    size_t totalGlobalMem = size_t(16) << 30;
};

inline hipError_t hipMalloc(void **ptr, size_t bytes) {
    *ptr = std::malloc(bytes ? bytes : 1);
    return *ptr ? hipSuccess : hipErrorOutOfMemory;
}
inline hipError_t hipFree(void *ptr) {
    std::free(ptr);
    return hipSuccess;
}
inline hipError_t hipMemcpy(void *dst, const void *src, size_t bytes, hipMemcpyKind) {
    std::memcpy(dst, src, bytes);
    return hipSuccess;
}
inline hipError_t hipMemcpyAsync(void *dst, const void *src, size_t bytes, hipMemcpyKind, hipStream_t) {
    std::memcpy(dst, src, bytes);
    return hipSuccess;
}
inline hipError_t hipMemset(void *dst, int value, size_t bytes) {
    std::memset(dst, value, bytes);
    return hipSuccess;
}
inline hipError_t hipMemsetAsync(void *dst, int value, size_t bytes, hipStream_t = nullptr) {
    std::memset(dst, value, bytes);
    return hipSuccess;
}
inline hipError_t hipStreamCreate(hipStream_t *stream) {
    *stream = new mock_hipStream_t();
    return hipSuccess;
}
inline hipError_t hipStreamCreateWithFlags(hipStream_t *stream, unsigned) {
    return hipStreamCreate(stream);
}
inline hipError_t hipStreamDestroy(hipStream_t stream) {
    delete stream;
    return hipSuccess;
}
inline hipError_t hipStreamSynchronize(hipStream_t) { return hipSuccess; }
inline hipError_t hipDeviceSynchronize() { return hipSuccess; }
inline hipError_t hipEventCreate(hipEvent_t *event) {
    *event = new mock_hipEvent_t();
    return hipSuccess;
}
inline hipError_t hipEventDestroy(hipEvent_t event) {
    delete event;
    return hipSuccess;
}
inline hipError_t hipEventRecord(hipEvent_t, hipStream_t = nullptr) { return hipSuccess; }
inline hipError_t hipEventSynchronize(hipEvent_t) { return hipSuccess; }
inline hipError_t hipEventElapsedTime(float *ms, hipEvent_t, hipEvent_t) {
    if (ms) *ms = 0.0f;
    return hipSuccess;
}
inline hipError_t hipGetLastError() { return hipSuccess; }
inline hipError_t hipPeekAtLastError() { return hipSuccess; }
inline const char *hipGetErrorString(hipError_t) { return "mock HIP error"; }
inline const char *hipGetErrorName(hipError_t) { return "hipSuccess"; }
inline hipError_t hipSetDevice(int) { return hipSuccess; }
inline hipError_t hipGetDevice(int *device) {
    if (device) *device = 0;
    return hipSuccess;
}
inline hipError_t hipGetDeviceCount(int *count) {
    if (count) *count = 1;
    return hipSuccess;
}
inline hipError_t hipGetDeviceProperties(hipDeviceProp_t *prop, int) {
    if (prop) *prop = hipDeviceProp_t{};
    return hipSuccess;
}
inline hipError_t hipMemGetInfo(size_t *free_bytes, size_t *total_bytes) {
    if (free_bytes) *free_bytes = size_t(8) << 30;
    if (total_bytes) *total_bytes = size_t(16) << 30;
    return hipSuccess;
}

template <class F, class... Args>
inline void mock_launch_kernel(F kernel, dim3, dim3, size_t, hipStream_t, Args... args) {
    if (false) kernel(args...);
}

#define hipLaunchKernelGGL(kernel, grid, block, shmem, stream, ...) \
    mock_launch_kernel((kernel), (grid), (block), (shmem), (stream), ##__VA_ARGS__)
