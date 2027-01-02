#pragma once
// Minimal CPU replay shim for patched W1 v3 + A139 w2.hip (host pass only).
#include <cstdint>
#include <cstddef>
#include <cstring>

#define __device__
#define __host__
#define __forceinline__ inline
#define __global__
#define __shared__ static
#define __launch_bounds__(x)
#define __align__(x) __attribute__((aligned(x)))

struct dim3 {
    unsigned x, y, z;
    constexpr dim3(unsigned x_ = 1u, unsigned y_ = 1u, unsigned z_ = 1u)
        : x(x_), y(y_), z(z_) {}
};
struct uint4 { unsigned x, y, z, w; };
struct float2 { float x, y; };

using hipError_t = int;
using hipStream_t = void*;
inline constexpr hipError_t hipSuccess = 0;
inline constexpr hipError_t hipErrorInvalidValue = 1;

enum hipMemcpyKind { hipMemcpyHostToDevice = 1, hipMemcpyDeviceToHost = 2 };

extern dim3 threadIdx, blockIdx, blockDim, gridDim;
extern bool mock_sync_return;

inline hipError_t hipGetLastError() { return hipSuccess; }
inline hipError_t hipMemsetAsync(void*, int, size_t, hipStream_t) {
    return hipSuccess;
}
inline hipError_t hipMemcpyAsync(void*, const void*, size_t, hipMemcpyKind,
                                 hipStream_t) {
    return hipSuccess;
}
inline void atomicOr(uint32_t* p, uint32_t v) { *p |= v; }
inline float __fadd_rn(float a, float b) { return a + b; }
inline float __fsub_rn(float a, float b) { return a - b; }
inline float __fmul_rn(float a, float b) { return a * b; }
inline float __fdiv_rn(float a, float b) { return a / b; }
inline float __fmaf_rn(float a, float b, float c) { return __builtin_fmaf(a, b, c); }
uint32_t __ballot_sync(unsigned long long mask, int pred);
int __any(int pred);

#define __syncthreads() do { if (mock_sync_return) return; } while (0)
#define hipLaunchKernelGGL(kernel, grid, block, shmem, stream, ...) \
    do { (void)(grid); (void)(block); (void)(shmem); (void)(stream); } while (0)
