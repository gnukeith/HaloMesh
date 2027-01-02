#pragma once
// Host stand-ins so the verbatim device sources can be compiled and executed
// on the development CPU. Nothing here is a claim about device behaviour: the
// only intrinsics modelled are the ones whose result is provably exact for the
// operand class (see diff.cpp, section "reduction model"), and the models
// reproduce the device data movement step for step.
#include <cstdint>
#include <cmath>
#include <cstring>

#define __device__
#define __global__
#define __forceinline__ inline

#define HM_ENGRAM_ROW_SLOT_BYTES 272u   // transport/include/halomesh_transport.h:572
#define HM_RDMA_SIGNAL_ERROR UINT64_MAX  // transport/include/halomesh_transport.h:486

// ---- lane model ----------------------------------------------------------
// A 32-lane wave. Phase A stages each lane's value, phase B performs the
// reduction with the device's own step order.
extern uint32_t g_stage[32];
extern unsigned g_lane;
extern bool g_capture;
extern unsigned long g_reject_calls;

struct Dim3 { unsigned x; };
extern Dim3 blockIdx, threadIdx, blockDim;

static inline uint32_t atomicCAS(uint32_t *p, uint32_t cmp, uint32_t val) {
    uint32_t old = *p;
    if (old == cmp) *p = val;
    return old;
}
static inline uint64_t d04_atomic_load(const uint64_t *p, int, int) { return *p; }
#undef __ATOMIC_ACQUIRE
#define __ATOMIC_ACQUIRE 0
#define __HIP_MEMORY_SCOPE_SYSTEM 0
#define __hip_atomic_load(p, o, s) d04_atomic_load((p), (o), (s))

static inline unsigned max(unsigned a, unsigned b) { return a > b ? a : b; }

static inline float __shfl_xor(float v, int mask, int width) {
    (void)width;
    unsigned base = g_lane & ~3u, self = g_lane & 3u;
    if (g_capture) { g_stage[g_lane] = __builtin_bit_cast(uint32_t, v); return v; }
    uint32_t other = g_stage[base + ((self ^ unsigned(mask)) & 3u)];
    return fmaxf(v, __builtin_bit_cast(float, other));
}

template <unsigned Mask, class T> inline T exchange(T v) {
    static_assert(Mask == 16, "only the 16-lane row swap is modelled");
    unsigned u = __builtin_bit_cast(unsigned, v);
    if (g_capture) { g_stage[g_lane] = u; return v; }
    return __builtin_bit_cast(T, g_stage[g_lane ^ 16u]);
}

// ---- reference-v8 sources, unmodified ------------------------------------
#include "halomesh_kernels.h"
#include "formats.hpp"

namespace hm {
#include "v8_extract_common.inc"
template <unsigned Width> inline float maximum(float v) {
    static_assert(Width == 4, "only the quad reduction is modelled");
    if (g_capture) { g_stage[g_lane] = __builtin_bit_cast(uint32_t, v); return v; }
    unsigned base = g_lane & ~3u, self = g_lane & 3u;
    float q[4];
    for (unsigned j = 0; j < 4; ++j) q[j] = __builtin_bit_cast(float, g_stage[base + j]);
    q[self] = v;
    // v_max_f32_dpp quad_perm:[2,3,0,1] then quad_perm:[1,0,3,2]
    float t[4];
    for (unsigned j = 0; j < 4; ++j) t[j] = fmaxf(q[j], q[(j + 2u) & 3u]);
    float u[4];
    for (unsigned j = 0; j < 4; ++j) u[j] = fmaxf(t[j], t[j ^ 1u]);
    return u[self];
}
} // namespace hm

namespace hmrt {
struct DecodeState {
    uint32_t p0, rows, start, span;
    const uint8_t *engram[2]{};
};
#include "v8_extract_pipeline.inc"
namespace ops {
namespace {
#include "v8_extract_ops.inc"
} // namespace
} // namespace ops
} // namespace hmrt

namespace {
using namespace hm;
#include "v8_extract_linear.inc"
} // namespace
