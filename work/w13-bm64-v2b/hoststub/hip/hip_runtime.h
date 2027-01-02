// Minimal CPU-side <hip/hip_runtime.h> stub for w13_bm64_v2_bench.hip.
// Compile bench.hip with -DW13_HOST_STUB -I hoststub to syntax-check it with
// g++/clang++ and to run the host harness end to end on a CPU-only box.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

using std::isfinite;

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic ignored "-Wcomment"
#pragma GCC diagnostic ignored "-Wunknown-pragmas"
#endif

struct uint2 {
    unsigned x = 0, y = 0;
};
struct uint4 {
    unsigned x = 0, y = 0, z = 0, w = 0;
};
struct float4 {
    float x = 0, y = 0, z = 0, w = 0;
};
struct hipdim3 {
    unsigned x = 1, y = 1, z = 1;
    hipdim3() = default;
    hipdim3(unsigned x_, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
};
using dim3 = hipdim3;

inline hipdim3 threadIdx{0, 0, 0};
inline hipdim3 blockIdx{0, 0, 0};
inline hipdim3 blockDim{256, 1, 1};
inline hipdim3 gridDim{80, 1, 1};

#define __host__
#define __device__
#define __global__
#define __shared__ static
#define __launch_bounds__(...)
#define __forceinline__ inline
#define __CLK_LOCAL_MEM_FENCE 0
#define __work_group_barrier(x) ((void)0)
#define __builtin_amdgcn_sched_barrier(x) ((void)(x))
#define __builtin_amdgcn_permlanex16(a, b, c, d, e, f) \
    ((void)(a), (void)(c), (void)(d), (void)(e), (void)(f), (b))
#define __builtin_amdgcn_ds_swizzle(u, m) ((void)(m), (u))
#define __builtin_amdgcn_update_dpp(a, b, c, d, e, f) \
    ((void)(a), (void)(c), (void)(d), (void)(e), (void)(f), (b))
#define __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c) ((void)(a), (void)(b), (c))
#define asm(...) ((void)0)

inline unsigned atomicCAS(unsigned *addr, unsigned cmp, unsigned val) {
    const unsigned old = *addr;
    if (old == cmp) *addr = val;
    return old;
}

typedef int hipError_t;
constexpr hipError_t hipSuccess = 0;
enum hipMemcpyKind { hipMemcpyHostToDevice = 1, hipMemcpyDeviceToHost = 2 };

typedef void *hipStream_t;
struct hipEvent_st {};
using hipEvent_t = hipEvent_st *;

struct hipDeviceProp_t {
    char name[256];
    char gcnArchName[256];
};

struct hipFuncAttributes {
    size_t sharedSizeBytes = 0;
    size_t localSizeBytes = 0;
    int numRegs = 0;
    int maxThreadsPerBlock = 0;
};

namespace hipstub {

struct Stats {
    unsigned device_props_calls = 0;
    unsigned malloc_calls = 0;
    unsigned free_calls = 0;
    unsigned launch_count = 0;
    ~Stats() {
        if (std::getenv("W13_STUB_STATS")) {
            std::fprintf(stderr,
                         "[hipstub] props=%u mallocs=%u frees=%u launches=%u\n",
                         device_props_calls, malloc_calls, free_calls, launch_count);
        }
    }
};

inline Stats g_stats;

inline long reject_launch() {
    static const long v = [] {
        const char *e = std::getenv("W13_STUB_REJECT_LAUNCH");
        return e ? std::strtol(e, nullptr, 10) : -1L;
    }();
    return v;
}

inline float next_elapsed_ms() {
    static unsigned seq = 0;
    return 0.5f + 0.01f * float(++seq % 17);
}

} // namespace hipstub

inline const char *hipGetErrorString(hipError_t) { return "hipstub error"; }
inline hipError_t hipGetLastError() { return hipSuccess; }
inline hipError_t hipSetDevice(int) { return hipSuccess; }

inline hipError_t hipGetDeviceProperties(hipDeviceProp_t *prop, int) {
    ++hipstub::g_stats.device_props_calls;
    std::memset(prop, 0, sizeof(*prop));
    std::strcpy(prop->gcnArchName, "gfx1151");
    std::strcpy(prop->name, "HostStub gfx1151");
    return hipSuccess;
}

inline hipError_t hipMalloc(void **p, size_t bytes) {
    ++hipstub::g_stats.malloc_calls;
    *p = std::malloc(bytes);
    return *p ? hipSuccess : 1;
}

inline hipError_t hipFree(void *p) {
    ++hipstub::g_stats.free_calls;
    std::free(p);
    return hipSuccess;
}

inline hipError_t hipMemcpy(void *dst, const void *src, size_t bytes, hipMemcpyKind) {
    std::memcpy(dst, src, bytes);
    return hipSuccess;
}

inline hipError_t hipMemset(void *dst, int value, size_t bytes) {
    std::memset(dst, value, bytes);
    return hipSuccess;
}

inline hipError_t hipMemsetAsync(void *dst, int value, size_t bytes, hipStream_t) {
    std::memset(dst, value, bytes);
    return hipSuccess;
}

inline hipError_t hipEventCreate(hipEvent_t *ev) {
    *ev = new hipEvent_st();
    return hipSuccess;
}

inline hipError_t hipEventRecord(hipEvent_t, hipStream_t) { return hipSuccess; }
inline hipError_t hipEventSynchronize(hipEvent_t) { return hipSuccess; }

inline hipError_t hipEventElapsedTime(float *ms, hipEvent_t, hipEvent_t) {
    *ms = hipstub::next_elapsed_ms();
    return hipSuccess;
}

inline hipError_t hipEventDestroy(hipEvent_t ev) {
    delete ev;
    return hipSuccess;
}
