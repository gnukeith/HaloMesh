// B08 host shim. Declarations only, so the UNMODIFIED reference sources compile for CPU.
// No HIP toolchain, no device code, no runtime: every entry point below is defined in
// stub_defs.cpp as a loud abort, so reaching a device path can never look like a pass.
#pragma once
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef void *hipStream_t;
typedef void *hipEvent_t;
typedef void *hipGraph_t;
typedef void *hipGraphExec_t;
typedef int hipError_t;
enum { hipSuccess = 0, hipErrorInvalidValue = 1, hipErrorNotReady = 600 };
typedef enum hipMemcpyKind {
    hipMemcpyHostToDevice = 1,
    hipMemcpyDeviceToHost = 2,
    hipMemcpyDeviceToDevice = 3
} hipMemcpyKind;
enum { hipHostMallocDefault = 0, hipHostMallocCoherent = 1, hipHostMallocMapped = 2 };
enum { hipEventDisableTiming = 2 };
enum { hipStreamNonBlocking = 1 };
enum { hipStreamCaptureModeThreadLocal = 1 };
enum { hipDeviceAttributeMultiprocessorCount = 63 };

hipError_t hipMemcpyAsync(void *, const void *, size_t, hipMemcpyKind, hipStream_t);
hipError_t hipMemcpy(void *, const void *, size_t, hipMemcpyKind);
hipError_t hipMemsetAsync(void *, int, size_t, hipStream_t);
hipError_t hipGetLastError(void);
hipError_t hipPeekAtLastError(void);
const char *hipGetErrorString(hipError_t);
hipError_t hipStreamSynchronize(hipStream_t);
hipError_t hipStreamQuery(hipStream_t);
hipError_t hipStreamCreateWithFlags(hipStream_t *, unsigned);
hipError_t hipStreamDestroy(hipStream_t);
hipError_t hipStreamBeginCapture(hipStream_t, int);
hipError_t hipStreamEndCapture(hipStream_t, hipGraph_t *);
hipError_t hipGraphInstantiate(hipGraphExec_t *, hipGraph_t, void *, void *, unsigned long long);
hipError_t hipGraphLaunch(hipGraphExec_t, hipStream_t);
hipError_t hipGraphDestroy(hipGraph_t);
hipError_t hipGraphExecDestroy(hipGraphExec_t);
hipError_t hipMalloc(void **, size_t);
hipError_t hipFree(void *);
hipError_t hipMemGetInfo(size_t *, size_t *);
hipError_t hipHostMalloc(void **, size_t, unsigned);
hipError_t hipHostFree(void *);
hipError_t hipHostGetDevicePointer(void **, void *, unsigned);
hipError_t hipHostUnregister(void *);
hipError_t hipEventCreateWithFlags(hipEvent_t *, unsigned);
hipError_t hipEventDestroy(hipEvent_t);
hipError_t hipEventRecord(hipEvent_t, hipStream_t);
hipError_t hipEventSynchronize(hipEvent_t);
hipError_t hipGetDevice(int *);
hipError_t hipSetDevice(int);
hipError_t hipDeviceGetAttribute(int *, int, int);
#ifdef __cplusplus
}
// HIP ships C++ template overloads for the typed allocation entry points; mirror them so the
// unmodified sources compile without casts.
template <class T>
static inline hipError_t hipMalloc(T **ptr, size_t bytes) {
    return hipMalloc(reinterpret_cast<void **>(ptr), bytes);
}
template <class T>
static inline hipError_t hipHostMalloc(T **ptr, size_t bytes, unsigned flags) {
    return hipHostMalloc(reinterpret_cast<void **>(ptr), bytes, flags);
}
template <class T>
static inline hipError_t hipHostGetDevicePointer(T **dev, void *host, unsigned flags) {
    return hipHostGetDevicePointer(reinterpret_cast<void **>(dev), host, flags);
}
#endif
