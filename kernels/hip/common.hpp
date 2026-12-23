#pragma once
#include <hip/hip_runtime.h>
#include "halomesh_kernels.h"
#include "formats.hpp"

namespace hm {
inline hipStream_t stream(hm_context c) {
    return static_cast<hipStream_t>(c.stream);
}
inline hm_status_t launched() {
    return hipGetLastError() == hipSuccess ? HM_OK : HM_HIP_ERROR;
}
template <class Launch> hm_status_t dispatch_rows(unsigned m, Launch run) {
    switch (m) {
    case 2: return run.template operator()<2>();
    case 3: return run.template operator()<3>();
    case 4: return run.template operator()<4>();
    case 5: return run.template operator()<5>();
    case 6: return run.template operator()<6>();
    case 7: return run.template operator()<7>();
    case 8: return run.template operator()<8>();
    default: return HM_INVALID_ARGUMENT;
    }
}
inline bool aligned(const void *p, unsigned n = 16) {
    return p && (reinterpret_cast<uintptr_t>(p) & (n - 1)) == 0;
}
inline bool valid_output(void *y, hm_dtype_t type) {
    return (type == HM_BF16 && aligned(y, 2)) || (type == HM_FP32 && aligned(y, 4));
}
inline bool valid(hm_context c) {
    return aligned(c.device_error, 4);
}

__device__ inline void reject(uint32_t *err, hm_status_t code = HM_NONFINITE) {
    atomicCAS(err, 0u, uint32_t(code));
}
__device__ inline void store(void *y, hm_dtype_t type, size_t i, float v, uint32_t *err) {
    if (!isfinite(v)) reject(err);
    if (type == HM_FP32)
        static_cast<float *>(y)[i] = v;
    else {
        uint16_t b = bf16(v);
        if ((b & 0x7f80) == 0x7f80) reject(err);
        static_cast<hm_bf16 *>(y)[i] = b;
    }
}
__device__ inline float sum_wave(float v) {
    for (int mask = 16; mask; mask >>= 1)
        v += __shfl_xor(v, mask, 32);
    return v;
}
template <int Width> __device__ inline float maximum(float v) {
    for (int mask = Width / 2; mask; mask >>= 1)
        v = fmaxf(v, __shfl_xor(v, mask, Width));
    return v;
}
template <class T> __device__ inline T load(const void *p) {
    T v;
    __builtin_memcpy(&v, __builtin_assume_aligned(p, alignof(T)), sizeof(v));
    return v;
}

// Only LDS is exchanged across waves. A global fence here invalidates the
// vector cache on gfx11, including the next tile being prefetched.
__device__ inline void sync_lds() {
    __work_group_barrier(__CLK_LOCAL_MEM_FENCE);
}

using BfFragment = short __attribute__((ext_vector_type(16)));
__device__ inline BfFragment other_half(BfFragment v) {
    using Words = unsigned __attribute__((ext_vector_type(8)));
    auto u = __builtin_bit_cast(Words, v);
#pragma unroll
    for (int i = 0; i < 8; i++)
        u[i] = __shfl_xor(u[i], 16, 32);
    return __builtin_bit_cast(BfFragment, u);
}

// Each strip stores eight BF16 values per row. A group of eight lanes
// reads all 32 LDS banks even after the row permutation.
template <unsigned Rows> struct BfTile {
    static_assert(Rows % 8 == 0);
    using Strip = unsigned short __attribute__((ext_vector_type(8)));
    struct Halves {
        Strip lo, hi;
    };
    Strip strip[4][Rows];

    __device__ void put_strip(unsigned r, unsigned j, Strip v) {
        strip[j][strip_row(r, j)] = v;
    }
    __device__ void put(unsigned r, unsigned half, BfFragment f) {
        auto v = __builtin_bit_cast(Halves, f);
        put_strip(r, 2 * half, v.lo);
        put_strip(r, 2 * half + 1, v.hi);
    }
    __device__ BfFragment get(unsigned r, unsigned half) const {
        unsigned j = 2 * half;
        Halves v{strip[j][strip_row(r, j)], strip[j + 1][strip_row(r, j + 1)]};
        return __builtin_bit_cast(BfFragment, v);
    }
};
} // namespace hm
