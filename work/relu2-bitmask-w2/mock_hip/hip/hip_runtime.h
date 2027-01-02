#pragma once
// Minimal host-syntax mock of the ROCm HIP runtime API for
// `clang++ -x c++ -fsyntax-only -D__HIPCC__ -Imock_hip` on the relu2-bitmask-w2
// .hip files. Never linked or executed.
#include <cmath>
#include <cstddef>
#include <cstdint>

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
#define __shared__
#endif
#ifndef __forceinline__
#define __forceinline__ inline
#endif
#ifndef __launch_bounds__
#define __launch_bounds__(...)
#endif

struct dim3 {
    unsigned int x, y, z;
    dim3(unsigned int ax = 1u, unsigned int ay = 1u, unsigned int az = 1u)
        : x(ax), y(ay), z(az) {}
};

static const dim3 threadIdx{0u, 0u, 0u};
static const dim3 blockIdx{0u, 0u, 0u};
static const dim3 blockDim{128u, 1u, 1u};
static const dim3 gridDim{1u, 1u, 1u};

using hipError_t = int;
using hipStream_t = void *;
using hipEvent_t = void *;
enum hipMemcpyKind { hipMemcpyHostToDevice = 1, hipMemcpyDeviceToHost = 2 };
inline constexpr int hipSuccess = 0;
inline constexpr unsigned int hipStreamNonBlocking = 1u;

struct hipDeviceProp_t {
    char gcnArchName[256];
};

inline void atomicOr(uint32_t *p, uint32_t v) { *p |= v; }
inline void __syncthreads() {}
inline float __shfl_xor(float v, int, int = 32) { return v; }
inline unsigned int __shfl_xor(unsigned int v, int, int = 32) { return v; }
inline int __shfl_xor(int v, int, int = 32) { return v; }

inline hipError_t hipGetDeviceCount(int *n) { *n = 1; return hipSuccess; }
inline hipError_t hipSetDevice(int) { return hipSuccess; }
inline hipError_t hipGetDeviceProperties(hipDeviceProp_t *p, int) {
    const char *n = "gfx1151";
    std::size_t i = 0;
    for (; n[i] && i + 1 < sizeof(p->gcnArchName); ++i) p->gcnArchName[i] = n[i];
    p->gcnArchName[i] = '\0';
    return hipSuccess;
}
inline const char *hipGetErrorString(hipError_t) { return "mock"; }
inline hipError_t hipStreamCreateWithFlags(hipStream_t *s, unsigned int) {
    *s = reinterpret_cast<void *>(1);
    return hipSuccess;
}
inline hipError_t hipStreamDestroy(hipStream_t) { return hipSuccess; }
inline hipError_t hipStreamSynchronize(hipStream_t) { return hipSuccess; }
inline hipError_t hipDeviceSynchronize() { return hipSuccess; }
inline hipError_t hipEventCreate(hipEvent_t *e) {
    *e = reinterpret_cast<void *>(2);
    return hipSuccess;
}
inline hipError_t hipEventRecord(hipEvent_t, hipStream_t = nullptr) { return hipSuccess; }
inline hipError_t hipEventSynchronize(hipEvent_t) { return hipSuccess; }
inline hipError_t hipEventElapsedTime(float *ms, hipEvent_t, hipEvent_t) {
    *ms = 0.25f;
    return hipSuccess;
}
inline hipError_t hipEventDestroy(hipEvent_t) { return hipSuccess; }
inline hipError_t hipMalloc(void **p, std::size_t n) {
    static unsigned char dummy[64];
    (void)n;
    *p = dummy;
    return hipSuccess;
}
inline hipError_t hipFree(void *) { return hipSuccess; }
inline hipError_t hipMemcpy(void *, const void *, std::size_t, hipMemcpyKind) {
    return hipSuccess;
}
inline hipError_t hipMemcpyAsync(void *, const void *, std::size_t, hipMemcpyKind,
                                 hipStream_t = nullptr) {
    return hipSuccess;
}
inline hipError_t hipMemset(void *, int, std::size_t) { return hipSuccess; }
inline hipError_t hipMemsetAsync(void *, int, std::size_t, hipStream_t = nullptr) {
    return hipSuccess;
}
inline hipError_t hipGetLastError() { return hipSuccess; }

#define HIP_KERNEL_NAME(...) __VA_ARGS__
#define hipLaunchKernelGGL(kname, nblocks, nthreads, shm, stream_, ...)                 \
    do {                                                                                \
        (void)dim3(nblocks);                                                            \
        (void)dim3(nthreads);                                                           \
        (void)(shm);                                                                    \
        (void)(stream_);                                                                \
        kname(__VA_ARGS__);                                                             \
    } while (0)
