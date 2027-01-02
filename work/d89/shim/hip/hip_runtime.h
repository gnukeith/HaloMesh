#pragma once
#include <cstddef>
#include <cstdint>
typedef struct ihipStream_t* hipStream_t;
typedef struct ihipEvent_t* hipEvent_t;
typedef struct ihipGraph_t* hipGraph_t;
typedef int hipError_t;
enum hipMemcpyKind { hipMemcpyHostToHost=0, hipMemcpyHostToDevice=1, hipMemcpyDeviceToHost=2, hipMemcpyDeviceToDevice=3, hipMemcpyDefault=4 };
enum hipStreamCaptureMode { hipStreamCaptureModeGlobal=0, hipStreamCaptureModeThreadLocal=1, hipStreamCaptureModeRelaxed=2 };
#define hipSuccess 0
#define hipErrorInvalidValue 1
#define hipHostMallocCoherent 1u
#define hipHostMallocMapped 2u
hipError_t hipMemcpyAsync(void*, const void*, size_t, hipMemcpyKind, hipStream_t);
hipError_t hipMemsetAsync(void*, int, size_t, hipStream_t);
hipError_t hipStreamSynchronize(hipStream_t);
hipError_t hipGetLastError();
hipError_t hipEventRecord(hipEvent_t, hipStream_t);
hipError_t hipStreamWaitEvent(hipStream_t, hipEvent_t, unsigned int);
hipError_t hipHostMalloc(void**, size_t, unsigned int);
hipError_t hipHostFree(void*);
hipError_t hipHostGetDevicePointer(void**, void*, unsigned int);
hipError_t hipStreamBeginCapture(hipStream_t, hipStreamCaptureMode);
hipError_t hipStreamEndCapture(hipStream_t, hipGraph_t*);
hipError_t hipGraphInstantiate(void**, hipGraph_t, void*, const char*, size_t);
hipError_t hipGraphLaunch(void*, hipStream_t);
template <class T> inline hipError_t hipHostMalloc(T **ptr, size_t size, unsigned int flags) {
    return hipHostMalloc(reinterpret_cast<void **>(ptr), size, flags);
}
