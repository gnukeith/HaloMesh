#pragma once
#ifdef __HIPCC__
#include <hip/hip_runtime.h>
#endif
#include "packed.hpp"

// HMZ3-v2 (256-weight superblock prefix) view and zero-LUT block helpers.
// Format version 3 replaces the per-32-block uint32_t prefix array with one
// cumulative-escape prefix per 256-weight superblock (8 blocks).
//
// Binding for kernel callers:
//   * `super_prefix[s]` is the cumulative escape count before block `8*s`.
//   * A block's ZipBlock::base is `super_prefix[block / 8]` plus the popcounts
//     of `planes[0] & planes[1] & planes[2]` for the preceding blocks inside
//     that superblock (at most seven popcounts).
//   * `unzip8` below reuses the existing kernel decoder unchanged; only the
//     block base source changes. No lookup tables are introduced.
//   * Encoders write zero padding in planes bits beyond `n` in the last block.
#ifdef __HIPCC__
#define HM_ZIP3_PACK __host__ __device__ __forceinline__
#else
#define HM_ZIP3_PACK inline
#endif

namespace hm {

struct hm_zip3_v2 {
    const uint8_t *sign_mantissa;
    const uint32_t *planes;        // [ceil(n/32), 3]
    const uint32_t *super_prefix;  // [ceil(ceil(n/32)/8)]
    const uint8_t *exponents;      // escapes including trailing sentinel
    uint8_t first;
};

HM_ZIP3_PACK unsigned zip3v2_block_base(hm_zip3_v2 w, size_t block) {
    const size_t super = block >> 3;
    const size_t start = super << 3;
    unsigned base = w.super_prefix[super];
#ifdef __HIPCC__
#pragma unroll 7
#endif
    for (size_t b = start; b < block; ++b) {
        const uint32_t *p = w.planes + 3 * b;
        base += __builtin_popcount(p[0] & p[1] & p[2]);
    }
    return base;
}

HM_ZIP3_PACK ZipBlock zip_block(hm_zip3_v2 w, size_t block) {
    const uint32_t *p = w.planes + 3 * block;
    return {p[0], p[1], p[2], zip3v2_block_base(w, block)};
}

HM_ZIP3_PACK hm_zip3 zip3v2_base_view(hm_zip3_v2 w) {
    // unzip8 never reads `hm_zip3::prefix`; ZipBlock carries the block base.
    return {w.sign_mantissa, w.planes, w.super_prefix, w.exponents, w.first};
}

HM_ZIP3_PACK ZipStrip unzip8(hm_zip3_v2 w, ZipBlock p, size_t i, uint64_t sign_mantissa) {
    return unzip8(zip3v2_base_view(w), p, i, sign_mantissa);
}
HM_ZIP3_PACK ZipStrip unzip8(hm_zip3_v2 w, ZipBlock p, size_t i) {
    uint64_t sm;
    __builtin_memcpy(&sm, w.sign_mantissa + i, sizeof(sm));
    return unzip8(w, p, i, sm);
}
HM_ZIP3_PACK hm_bf16 unzip(hm_zip3_v2 w, size_t i) {
    return unzip8(w, zip_block(w, i / 32), i & ~size_t(7))[i % 8];
}

#undef HM_ZIP3_PACK
} // namespace hm
