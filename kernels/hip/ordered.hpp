#pragma once
#include "packed.hpp"

namespace hm {
// Each lane retains GEMV's four FMA chains for every output in its tile.
// Both columns reuse the activation strip and all rows reuse the two weights.
struct OrderedProjection {
    static constexpr unsigned rows = 8, cols = 2;
    float acc[rows][cols][4]{};

#ifdef __HIPCC__
    __host__ __device__ __forceinline__
#endif
    void accumulate(const hm_bf16 *x, const hm_bf16 *w, unsigned nr, unsigned nc, unsigned k,
                    unsigned lane) {
        // Point unused strips in the last tile at live data. Only live outputs
        // are stored, and the K loop needs no conditional loads.
        const hm_bf16 *second = nc == 2 ? w + k : w;
        for (unsigned group = lane; group < k / 8; group += 32) {
            unsigned i = group * 8;
            hm_bf16 a[8], b[8];
            __builtin_memcpy(a, __builtin_assume_aligned(w + i, 16), sizeof(a));
            __builtin_memcpy(b, __builtin_assume_aligned(second + i, 16), sizeof(b));
#ifdef __HIPCC__
#pragma unroll
#endif
            for (unsigned r = 0; r < rows; ++r) {
                const auto *src = x + (r < nr ? size_t(r) * k : 0) + i;
                hm_bf16 input[8];
                __builtin_memcpy(input, __builtin_assume_aligned(src, 16), sizeof(input));
                dense_accumulate(acc[r][0], a, input);
                dense_accumulate(acc[r][1], b, input);
            }
        }
    }
};
} // namespace hm
