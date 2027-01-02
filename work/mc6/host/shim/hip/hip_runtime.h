#ifndef HM_HOST_HIP_SHIM_H
#define HM_HOST_HIP_SHIM_H
// Host stand-in for <hip/hip_runtime.h>. Declares only the symbols the
// runtime translation units name, so -fsyntax-only can check the real
// forward.cpp scope and type correctness without a HIP toolchain or device.
#include <stddef.h>
#include <stdint.h>

struct ihipStream_t;
struct ihipEvent_t;
typedef struct ihipStream_t *hipStream_t;
typedef struct ihipEvent_t *hipEvent_t;

typedef enum {
    hipSuccess = 0,
    hipErrorInvalidValue = 1,
    hipErrorOutOfMemory = 2,
    hipErrorUnknown = 1000
} hipError_t;

typedef enum {
    hipMemcpyHostToHost = 0,
    hipMemcpyHostToDevice = 1,
    hipMemcpyDeviceToHost = 2,
    hipMemcpyDeviceToDevice = 3
} hipMemcpyKind;

#define hipHostMallocCoherent 0x01u
#define hipHostMallocMapped 0x02u

extern "C" {
hipError_t hipMemcpyAsync(void *dst, const void *src, size_t bytes, hipMemcpyKind kind,
                          hipStream_t stream);
hipError_t hipMemsetAsync(void *dst, int value, size_t bytes, hipStream_t stream);
hipError_t hipStreamSynchronize(hipStream_t stream);
hipError_t hipStreamWaitEvent(hipStream_t stream, hipEvent_t event, unsigned flags);
hipError_t hipEventRecord(hipEvent_t event, hipStream_t stream);
hipError_t hipGetLastError(void);
hipError_t hipHostMallocRaw(void **ptr, size_t bytes, unsigned flags);
hipError_t hipHostFree(void *ptr);
hipError_t hipHostGetDevicePointerRaw(void **device, void *host, unsigned flags);
}
// HIP declares the two pointer-out entry points as templates in C++.
template <class T> hipError_t hipHostMalloc(T **ptr, size_t bytes, unsigned flags) {
    return hipHostMallocRaw(reinterpret_cast<void **>(ptr), bytes, flags);
}
template <class T, class H>
hipError_t hipHostGetDevicePointer(T **device, H *host, unsigned flags) {
    return hipHostGetDevicePointerRaw(reinterpret_cast<void **>(device),
                                      const_cast<void *>(static_cast<const void *>(host)), flags);
}
#endif
