#pragma once
#include "../hip/formats.hpp"

// Standalone benchmark only. Keep the two decoders available for
// side-by-side measurements without changing the routed expert kernels.
namespace v14 {
#ifdef __HIPCC__
#define HM_PAIR __host__ __device__ __forceinline__
#else
#define HM_PAIR inline
#endif
// The 256 signed pairs share 64 magnitudes. One copy per bank
// makes even adversarial input bytes conflict-free on wave32.
HM_PAIR unsigned fp4_pair_magnitude(unsigned pair) {
    return hm::fp4_bf16((pair & 7) | ((pair & 56) << 1)).lo;
}
HM_PAIR unsigned fp4_pair_index(unsigned byte, unsigned lane) {
    return ((byte & 7) << 5) | ((byte & 112) << 4) | lane;
}
HM_PAIR unsigned fp4_lookup(const unsigned *lut, unsigned byte, unsigned lane) {
    unsigned signs = ((byte & 8) << 12) | ((byte & 128) << 24);
    return lut[fp4_pair_index(byte, lane)] | signs;
}
#undef HM_PAIR
} // namespace v14
