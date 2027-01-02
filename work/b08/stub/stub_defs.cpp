// B08 host shim definitions. Every HIP entry point aborts loudly: the CPU trace must never
// enter a device path. The only benign shim is hmrt::ops::set_ctx, which the real
// step_plan_build calls to publish a device context that does not exist on this host.
#include <cstdio>
#include <cstdlib>

#include "hip/hip_runtime.h"

[[noreturn]] static void b08_device_path(const char *name) {
    std::fprintf(stderr, "B08 host trace: device entry '%s' reached; aborting\n", name);
    std::abort();
}

#define B08_TRAP(sig, name, call) \
    extern "C" sig name call { b08_device_path(#name); }

B08_TRAP(hipError_t, hipMemcpyAsync, (void *, const void *, size_t, hipMemcpyKind, hipStream_t))
B08_TRAP(hipError_t, hipMemcpy, (void *, const void *, size_t, hipMemcpyKind))
B08_TRAP(hipError_t, hipMemsetAsync, (void *, int, size_t, hipStream_t))
B08_TRAP(hipError_t, hipGetLastError, (void))
B08_TRAP(hipError_t, hipPeekAtLastError, (void))
B08_TRAP(const char *, hipGetErrorString, (hipError_t))
B08_TRAP(hipError_t, hipStreamSynchronize, (hipStream_t))
B08_TRAP(hipError_t, hipStreamQuery, (hipStream_t))
B08_TRAP(hipError_t, hipStreamCreateWithFlags, (hipStream_t *, unsigned))
B08_TRAP(hipError_t, hipStreamDestroy, (hipStream_t))
B08_TRAP(hipError_t, hipStreamBeginCapture, (hipStream_t, int))
B08_TRAP(hipError_t, hipStreamEndCapture, (hipStream_t, hipGraph_t *))
B08_TRAP(hipError_t, hipGraphInstantiate, (hipGraphExec_t *, hipGraph_t, void *, void *, unsigned long long))
B08_TRAP(hipError_t, hipGraphLaunch, (hipGraphExec_t, hipStream_t))
B08_TRAP(hipError_t, hipGraphDestroy, (hipGraph_t))
B08_TRAP(hipError_t, hipGraphExecDestroy, (hipGraphExec_t))
B08_TRAP(hipError_t, hipMalloc, (void **, size_t))
B08_TRAP(hipError_t, hipFree, (void *))
B08_TRAP(hipError_t, hipMemGetInfo, (size_t *, size_t *))
B08_TRAP(hipError_t, hipHostMalloc, (void **, size_t, unsigned))
B08_TRAP(hipError_t, hipHostFree, (void *))
B08_TRAP(hipError_t, hipHostGetDevicePointer, (void **, void *, unsigned))
B08_TRAP(hipError_t, hipHostUnregister, (void *))
B08_TRAP(hipError_t, hipEventCreateWithFlags, (hipEvent_t *, unsigned))
B08_TRAP(hipError_t, hipEventDestroy, (hipEvent_t))
B08_TRAP(hipError_t, hipEventRecord, (hipEvent_t, hipStream_t))
B08_TRAP(hipError_t, hipEventSynchronize, (hipEvent_t))
B08_TRAP(hipError_t, hipGetDevice, (int *))
B08_TRAP(hipError_t, hipSetDevice, (int))
B08_TRAP(hipError_t, hipDeviceGetAttribute, (int *, int, int))

extern "C" void b08_trap(const char *name) {
    std::fprintf(stderr, "B08 host trace: trapped undefined symbol %s\n", name);
    std::fflush(stderr);
}

namespace hmrt {
namespace ops {
// Real declaration from runtime_internal.hpp; the device implementation lives in runtime_ops.hip.
void set_ctx(void *stream, uint32_t *device_error) {
    (void)stream;
    (void)device_error;
}
} // namespace ops
} // namespace hmrt
