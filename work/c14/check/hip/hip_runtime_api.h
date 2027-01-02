// Offline test double for the HIP runtime API. Never shipped: it exists so the
// shared page-descriptor test can be executed and audited without a device.
// The surface is exactly what tests/test_index_shared.cpp calls.
#pragma once
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum hipError_t {
    hipSuccess = 0,
    hipErrorInvalidValue = 1,
    hipErrorOutOfMemory = 2,
    hipErrorUnknown = 3
} hipError_t;

typedef enum hipMemcpyKind {
    hipMemcpyHostToHost = 0,
    hipMemcpyHostToDevice = 1,
    hipMemcpyDeviceToHost = 2,
    hipMemcpyDeviceToDevice = 3
} hipMemcpyKind;

hipError_t hipMalloc(void **ptr, size_t size);
hipError_t hipFree(void *ptr);
hipError_t hipMemcpy(void *dst, const void *src, size_t sizeBytes, hipMemcpyKind kind);
hipError_t hipDeviceSynchronize(void);
hipError_t hipGetDeviceCount(int *count);
hipError_t hipGetLastError(void);
const char *hipGetErrorString(hipError_t hipError);

#ifdef __cplusplus
}
#endif
