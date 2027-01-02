#pragma once
// CPU-only HIP surface used only to compile collectives.cpp host code for d171.
#include <cstddef>
#include <cstdint>
typedef void *hipStream_t;
typedef void *hipEvent_t;
typedef int hipError_t;
constexpr hipError_t hipSuccess = 0;
enum hipMemcpyKind {
    hipMemcpyHostToHost = 0,
    hipMemcpyHostToDevice = 1,
    hipMemcpyDeviceToHost = 2,
    hipMemcpyDeviceToDevice = 3,
};
extern "C" {
hipError_t hipStreamSynchronize(hipStream_t);
hipError_t hipEventSynchronize(hipEvent_t);
hipError_t hipEventRecord(hipEvent_t, hipStream_t);
hipError_t hipMemcpyAsync(void *, const void *, size_t, hipMemcpyKind, hipStream_t);
hipError_t hipMemcpy(void *, const void *, size_t, hipMemcpyKind);
hipError_t hipMemsetAsync(void *, int, size_t, hipStream_t);
hipError_t hipFree(void *);
hipError_t hipMalloc(void **, size_t);
hipError_t hipMemGetInfo(size_t *, size_t *);
hipError_t hipHostMalloc(void **, size_t, unsigned);
hipError_t hipGetLastError();
constexpr unsigned hipHostMallocCoherent = 1;
}
