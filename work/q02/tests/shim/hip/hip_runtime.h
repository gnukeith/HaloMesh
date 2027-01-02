#pragma once
// CPU stand-in for <hip/hip_runtime.h>. Syntax/type checking only.
#include <cstdint>
#include <cstddef>
typedef void *hipStream_t;
typedef int hipError_t;
enum { hipSuccess = 0 };
struct dim3 { unsigned x = 1, y = 1, z = 1; dim3() = default; dim3(unsigned a) : x(a) {} dim3(unsigned a, unsigned b) : x(a), y(b) {} dim3(unsigned a, unsigned b, unsigned c) : x(a), y(b), z(c) {} };
struct uint4 { unsigned x, y, z, w; };
struct float4 { float x, y, z, w; };
struct int4 { int x, y, z, w; };
struct uchar4 { unsigned char x, y, z, w; };
hipError_t hipGetLastError();
hipError_t hipLaunchCooperativeKernel(const void *, dim3, dim3, void **, size_t, hipStream_t);
