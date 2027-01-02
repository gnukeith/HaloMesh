#pragma once
// Host stand-ins so the verbatim device text can be compiled and executed on the
// development CPU. Nothing here is a claim about device behaviour: the only
// collectives modelled are those whose result is provably exact for this
// operand class (see the "collective model" note below), and the models
// reproduce the device data movement step for step.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#define __device__
#define __global__
#define __forceinline__ inline

#define HM_ENGRAM_ROW_SLOT_BYTES 272u   // transport/include/halomesh_transport.h:572
#define HM_RDMA_SIGNAL_ERROR UINT64_MAX  // transport/include/halomesh_transport.h:486

struct Dim3 { unsigned x; };
extern Dim3 blockIdx, threadIdx, blockDim;

// ---- collective model ----------------------------------------------------
// A device collective exchanges values between lanes that execute the same
// instruction. The harness runs one thread at a time, so pass p resolves the
// collective call at index p: it stages that call's value for every thread, and
// every later pass reads the staged partner values. A pass that stages a call
// still returns the unresolved value, so a chain of n calls needs n + 1 passes
// for the last pass to see every call resolved. Call indices count from zero
// within one thread and are not reset inside a kernel body, so the operand
// producer's eight columns contribute 8 * 4 = 32 calls and needs 33 passes.
//
// The modelled reductions are exact for this operand class. Every argument
// reaching maximum<Width> is fmaxf(1.e-4f, expand(high)), which is never NaN
// and never negative, so a maximum over the lane group does not depend on the
// reduction order. The 8-lane and 4-lane shuffles carry the same class.
constexpr unsigned kStage = 33;
extern uint32_t g_stage[kStage][256];
extern unsigned g_call, g_pass, g_passes, g_thread;

static inline unsigned max(unsigned a, unsigned b) { return a > b ? a : b; }

static inline unsigned d05_call() {
    unsigned idx = g_call++;
    if (idx >= kStage) {
        std::fprintf(stderr, "collective call %u exceeds kStage %u\n", idx, kStage);
        std::abort();
    }
    return idx;
}
static inline unsigned d05_partner(unsigned mask, unsigned width) {
    unsigned base = g_thread & ~(width - 1), self = g_thread - base;
    return base + ((self ^ mask) & (width - 1));
}
static inline unsigned __shfl_xor(unsigned v, int mask, int width) {
    unsigned idx = d05_call();
    if (idx >= g_pass) {
        if (idx == g_pass) g_stage[idx][g_thread] = v;
        return v;
    }
    return g_stage[idx][d05_partner(unsigned(mask), unsigned(width))];
}
static inline float __shfl_xor(float v, int mask, int width) {
    unsigned idx = d05_call();
    if (idx >= g_pass) {
        if (idx == g_pass) g_stage[idx][g_thread] = __builtin_bit_cast(uint32_t, v);
        return v;
    }
    return __builtin_bit_cast(float,
                              g_stage[idx][d05_partner(unsigned(mask), unsigned(width))]);
}

// ---- host stand-ins for the two device atomics the extracted text uses ----
// Host execution is single threaded, so a plain compare-and-store is exactly
// the device atomicCAS and a plain read is exactly the acquire load.
static inline uint32_t atomicCAS(uint32_t *p, uint32_t compare, uint32_t value) {
    uint32_t old = *p;
    if (old == compare) *p = value;
    return old;
}
static inline uint64_t d05_atomic_load(const uint64_t *p, int, int) { return *p; }
#undef __ATOMIC_ACQUIRE
#define __ATOMIC_ACQUIRE 0
#define __HIP_MEMORY_SCOPE_SYSTEM 0
#define __hip_atomic_load(p, o, s) d05_atomic_load((p), (o), (s))

// ---- reference-v8 and candidate sources, unmodified ----------------------
#include "halomesh_kernels.h"
#include "formats.hpp"

namespace hm {
#include "v8_util.inc"
#include "v8_common.inc"
template <unsigned Mask, class T> inline T exchange(T v) {
    static_assert(Mask == 16, "only the 16-lane row swap is modelled");
    unsigned idx = d05_call();
    if (idx >= g_pass) {
        if (idx == g_pass) g_stage[idx][g_thread] = __builtin_bit_cast(uint32_t, v);
        return v;
    }
    return __builtin_bit_cast(T, g_stage[idx][g_thread ^ 16u]);
}
template <unsigned Width> inline float maximum(float v) {
    static_assert(Width == 4 || Width == 8 || Width == 16 || Width == 32);
    unsigned idx = d05_call();
    if (idx >= g_pass) {
        if (idx == g_pass) g_stage[idx][g_thread] = __builtin_bit_cast(uint32_t, v);
        return v;
    }
    unsigned base = g_thread & ~(Width - 1);
    float m = v;
    for (unsigned i = 0; i < Width; i++)
        m = fmaxf(m, __builtin_bit_cast(float, g_stage[idx][base + i]));
    return m;
}
#include "v8_fragment.inc"
} // namespace hm

#include "engram_operand.hpp"

namespace {
using namespace hm;
#include "v8_types.inc"
#include "v8_peak.inc"
#include "v8_group.inc"
#include "v8_quant_strip.inc"
#include "v8_stock_rules.inc"
} // namespace

namespace hmrt {
#include "cand_slice.inc"
struct DecodeState {
    uint32_t p0, rows, start, span;
    const uint8_t *engram[2]{};
};
#include "v8_valid_signal.inc"
namespace ops {
namespace {
#include "v8_ops_helpers.inc"
#include "v8_producer.inc"
#include "cand_producer.inc"
} // namespace
} // namespace ops
} // namespace hmrt
