#pragma once
// Host stand-ins so verbatim extracted device text compiles and runs on CPU.
// Nothing here is a claim about device timing. The collectives model lane
// exchanges exactly for the operand class: every value reaching maximum<Width>
// is a non-NaN float, so max reduction order is irrelevant. Each stage index is
// resolved by a later pass; width-16 producer conversion needs 5 collectives per
// column (4 shfl + exchange<16>) and 41 passes over 8 columns.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#define __device__
#define __global__
#define __forceinline__ inline

#define HM_ENGRAM_ROW_SLOT_BYTES 272u   // transport/include/halomesh_transport.h
#define HM_RDMA_SIGNAL_ERROR UINT64_MAX // transport/include/halomesh_transport.h

struct Dim3 { unsigned x; };
extern Dim3 blockIdx, threadIdx, blockDim;

constexpr unsigned kStage = 65;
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
} // namespace
} // namespace hmrt
