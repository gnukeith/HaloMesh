#pragma once
#include <cstddef>
#include <cstdint>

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

// The complete vocabulary must be finite, including nonwinning scores.
#ifdef __HIPCC__
__host__ __device__
#endif
inline bool valid_head(float score) { return __builtin_isfinite(score); }

} // namespace nemo
