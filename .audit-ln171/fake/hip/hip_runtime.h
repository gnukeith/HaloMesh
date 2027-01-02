#pragma once
/* Pure-CPU fake HIP declarations for HaloMesh eval7 runtime teardown review.
 * Synthetic developer-side test header only; no GPU or ROCm runtime required. */
#include <stddef.h>
#include <stdint.h>

typedef enum hipError_t {
    hipSuccess = 0,
    hipErrorNotReady = 1,
    hipErrorInvalidValue = 2,
    hipErrorOther = 3
} hipError_t;

typedef void *hipStream_t;
typedef void *hipEvent_t;
typedef void *hipGraph_t;
typedef void *hipGraphExec_t;
typedef void *hipGraphNode_t;
typedef void *hipCtx_t;

enum hipMemcpyKind {
    hipMemcpyHostToHost = 0,
    hipMemcpyHostToDevice = 1,
    hipMemcpyDeviceToHost = 2,
    hipMemcpyDeviceToDevice = 3,
    hipMemcpyDefault = 4
};

enum hipStreamCaptureMode {
    hipStreamCaptureModeGlobal = 0,
    hipStreamCaptureModeThreadLocal = 1,
    hipStreamCaptureModeRelaxed = 2
};

typedef enum hipStreamCaptureStatus {
    hipStreamCaptureStatusNone = 0,
    hipStreamCaptureStatusActive = 1,
    hipStreamCaptureStatusInvalidated = 2
} hipStreamCaptureStatus;

enum { hipHostMallocDefault = 0, hipHostMallocMapped = 1, hipHostMallocCoherent = 4 };
enum { hipHostRegisterPortable = 1, hipHostRegisterMapped = 2, hipMallocSignalMemory = 1 };
enum { hipStreamNonBlocking = 1 };
enum { hipEventDisableTiming = 2 };
enum {
    hipDeviceAttributeMultiprocessorCount = 1,
    hipDeviceAttributeCanUseStreamWaitValue = 2
};
enum {
    hipStreamMemOpWaitValue64 = 1,
    hipStreamMemOpWriteValue64 = 2,
    hipStreamWaitValueGte = 1,
    hipStreamSetCaptureDependencies = 1
};

typedef struct hipStreamBatchMemOpParams {
    unsigned operation;
    union {
        struct {
            void *address;
            uint64_t value64;
            unsigned flags;
        } waitValue;
        struct {
            void *address;
            uint64_t value64;
            unsigned flags;
        } writeValue;
    };
} hipStreamBatchMemOpParams;

typedef struct hipBatchMemOpNodeParams {
    hipCtx_t ctx;
    unsigned count;
    hipStreamBatchMemOpParams *paramArray;
    unsigned flags;
} hipBatchMemOpNodeParams;

#ifdef __cplusplus
struct dim3 {
    unsigned x, y, z;
    constexpr dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
};
#endif

#ifdef __cplusplus
extern "C" {
#endif
hipError_t hipMallocRaw(void **ptr, size_t size);
hipError_t hipFree(void *ptr);
hipError_t hipHostMallocRaw(void **ptr, size_t size, unsigned flags);
hipError_t hipHostFree(void *ptr);
hipError_t hipHostGetDevicePointer(void **dev, void *host, unsigned flags);
hipError_t hipHostRegister(void *ptr, size_t size, unsigned flags);
hipError_t hipHostUnregister(void *ptr);
hipError_t hipExtMallocWithFlags(void **ptr, size_t size, unsigned flags);
hipError_t hipMemcpy(void *dst, const void *src, size_t size, hipMemcpyKind kind);
hipError_t hipMemcpyAsync(void *dst, const void *src, size_t size, hipMemcpyKind kind,
                          hipStream_t stream);
hipError_t hipMemsetAsync(void *dst, int value, size_t size, hipStream_t stream);
hipError_t hipStreamSynchronize(hipStream_t stream);
hipError_t hipStreamQuery(hipStream_t stream);
hipError_t hipStreamCreateWithFlags(hipStream_t *stream, unsigned flags);
hipError_t hipStreamDestroy(hipStream_t stream);
hipError_t hipStreamBeginCapture(hipStream_t stream, hipStreamCaptureMode mode);
hipError_t hipStreamEndCapture(hipStream_t stream, hipGraph_t *graph);
hipError_t hipStreamGetCaptureInfo_v2(hipStream_t stream, hipStreamCaptureStatus *status,
                                      uint64_t *id, hipGraph_t *graph,
                                      const hipGraphNode_t **deps, size_t *numDeps);
hipError_t hipGraphAddBatchMemOpNode(hipGraphNode_t *node, hipGraph_t graph,
                                     const hipGraphNode_t *deps, size_t numDeps,
                                     const hipBatchMemOpNodeParams *params);
hipError_t hipStreamUpdateCaptureDependencies(hipStream_t stream, hipGraphNode_t *deps,
                                              size_t numDeps, unsigned flags);
hipError_t hipGraphInstantiate(hipGraphExec_t *exec, hipGraph_t graph, void *a, void *b,
                               size_t c);
hipError_t hipGraphDestroy(hipGraph_t graph);
hipError_t hipGraphExecDestroy(hipGraphExec_t exec);
hipError_t hipGraphLaunch(hipGraphExec_t exec, hipStream_t stream);
hipError_t hipEventCreateWithFlags(hipEvent_t *event, unsigned flags);
hipError_t hipEventDestroy(hipEvent_t event);
hipError_t hipEventRecord(hipEvent_t event, hipStream_t stream);
hipError_t hipEventSynchronize(hipEvent_t event);
hipError_t hipStreamWaitEvent(hipStream_t stream, hipEvent_t event, unsigned flags);
hipError_t hipGetDevice(int *device);
hipError_t hipSetDevice(int device);
hipError_t hipMemGetInfo(size_t *free_bytes, size_t *total_bytes);
hipError_t hipDeviceGetAttribute(int *value, int attr, int device);
hipError_t hipRuntimeGetVersion(int *version);
hipError_t hipGetProcAddress(const char *symbol, void **pfn, int hipVersion, uint64_t flags,
                             void *symbolStatus);
const char *hipGetErrorString(hipError_t status);
hipError_t hipGetLastError(void);
hipError_t hipPeekAtLastError(void);
#ifdef __cplusplus
}
template<class T> inline hipError_t hipMalloc(T **ptr, size_t size) {
    return hipMallocRaw(reinterpret_cast<void **>(ptr), size);
}
template<class T> inline hipError_t hipHostMalloc(T **ptr, size_t size, unsigned flags = 0) {
    return hipHostMallocRaw(reinterpret_cast<void **>(ptr), size, flags);
}
#endif
