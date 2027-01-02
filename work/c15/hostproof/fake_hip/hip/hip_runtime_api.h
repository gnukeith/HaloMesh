#pragma once
// CPU double of the host HIP API subset that tests/test_index_shared.cpp uses.
// Device memory is ordinary host memory, so the real test source can be
// compiled and run with no HIP toolchain, no GPU and no service.
#include <cstddef>

typedef enum { hipSuccess = 0, hipErrorInvalidValue = 1, hipErrorNoDevice = 2 } hipError_t;
typedef enum {
    hipMemcpyHostToHost = 0,
    hipMemcpyHostToDevice = 1,
    hipMemcpyDeviceToHost = 2,
    hipMemcpyDeviceToDevice = 3
} hipMemcpyKind;

const char *hipGetErrorString(hipError_t status);
hipError_t hipMalloc(void **p, size_t bytes);
hipError_t hipFree(void *p);
hipError_t hipMemcpy(void *dst, const void *src, size_t bytes, hipMemcpyKind kind);
hipError_t hipDeviceSynchronize();
hipError_t hipGetLastError();
hipError_t hipGetDeviceCount(int *count);
