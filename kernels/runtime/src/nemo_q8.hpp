#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace nemo {

// GGUF Q8_0 is a little-endian binary16 scale followed by 32 signed bytes.
// A product needs at most 18 significant bits and is exact in FP32.
struct Q8Block {
    uint16_t scale;
    int8_t q[32];
};
static_assert(sizeof(Q8Block) == 34 && offsetof(Q8Block, q) == 2);

#ifdef __HIPCC__
__host__ __device__
#endif
inline float q8_block_value(const Q8Block &block, uint32_t lane) {
    return float(__builtin_bit_cast(_Float16, block.scale)) * float(block.q[lane]);
}

#ifdef __HIPCC__
__host__ __device__
#endif
inline float q8_value(const Q8Block *blocks, uint32_t i) {
    const Q8Block &b = blocks[i / 32];
    return q8_block_value(b, i % 32);
}

// One wave lane advances through the same 32-value blocks in prompt and
// decode. The tile only shares loads across independent outputs.
template <unsigned Cols, class Weight>
#ifdef __HIPCC__
__host__ __device__ __forceinline__
#else
inline
#endif
void prompt_accumulate(float (&acc)[Cols][8], const float *x, const Weight *w,
                       uint32_t k, uint32_t row, uint32_t col, uint32_t lane) {
    constexpr bool raw = std::is_same_v<Weight, float>;
    const uint32_t blocks = k / 32u;
    const auto *src = x + size_t(row) * k;
    const auto *weight = w + size_t(col) * (raw ? k : blocks);
#ifdef __HIPCC__
#pragma unroll 2
#endif
    for (uint32_t b = 0; b < blocks; ++b) {
        float in[8];
        for (unsigned r = 0; r < 8; ++r)
            in[r] = src[size_t(r) * k + lane];
        for (unsigned j = 0; j < Cols; ++j) {
            float v;
            if constexpr (raw) v = weight[size_t(j) * k + lane];
            else v = q8_block_value(weight[size_t(j) * blocks], lane);
            for (unsigned r = 0; r < 8; ++r)
                acc[j][r] = fmaf(in[r], v, acc[j][r]);
        }
        src += 32;
        weight += raw ? 32u : 1u;
    }
}

} // namespace nemo
