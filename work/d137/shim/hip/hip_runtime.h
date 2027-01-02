#pragma once
#include <stdint.h>
typedef void *hipStream_t;
enum { hipSuccess = 0 };
inline int hipGetLastError() { return 0; }
