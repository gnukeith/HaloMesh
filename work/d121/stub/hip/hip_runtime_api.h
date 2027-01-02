#pragma once
#include <stddef.h>
typedef int hipError_t;
#define hipSuccess 0
typedef enum hipMemcpyKind {
    hipMemcpyHostToDevice = 1,
    hipMemcpyDeviceToHost = 2
} hipMemcpyKind;
inline hipError_t hipMalloc(void **p, size_t n) { (void)p; (void)n; return 0; }
inline hipError_t hipFree(void *p) { (void)p; return 0; }
inline hipError_t hipMemcpy(void *d, const void *s, size_t n, hipMemcpyKind k) {
    (void)d; (void)s; (void)n; (void)k; return 0;
}
inline hipError_t hipGetDeviceCount(int *n) { *n = 1; return 0; }
inline hipError_t hipDeviceSynchronize(void) { return 0; }
inline hipError_t hipGetLastError(void) { return 0; }
inline const char *hipGetErrorString(hipError_t) { return "ok"; }
