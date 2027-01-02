// Compile-only Wave32 candidate for the HMZ3-v2 superblock binding.
// One wave iteration decodes 8 blocks = 256 contiguous BF16 weights:
// lane l handles block l/4 and strip l%4. The superblock prefix is loaded
// once and each lane scans at most seven popcounts inside its superblock.
#include "../hip/zip3v2.hpp"

__global__ void zip3v2_decode_probe(hm::hm_zip3_v2 w, unsigned blocks, hm_bf16 *out) {
    const unsigned lane = threadIdx.x & 31;
    const size_t wave = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
    const size_t block0 = wave * 8;
    const unsigned in_super = lane >> 2;
    const size_t block = block0 + in_super;
    if (block >= blocks) return;
    unsigned base = w.super_prefix[wave];
#ifdef __HIPCC__
#pragma unroll 7
#endif
    for (unsigned b = 0; b < in_super; ++b) {
        const uint32_t *p = w.planes + 3 * (block0 + b);
        base += __builtin_popcount(p[0] & p[1] & p[2]);
    }
    const uint32_t *p = w.planes + 3 * block;
    hm::ZipBlock zb{p[0], p[1], p[2], base};
    const size_t i = block * 32 + (lane & 3) * 8;
    auto strip = hm::unzip8(w, zb, i);
    hm_bf16 *dst = out + i;
    for (unsigned j = 0; j < 8; ++j) dst[j] = strip[j];
}
