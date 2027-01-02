#pragma once

#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace hmrt {
namespace vision_order {

constexpr unsigned kDppV2TileSmall = 64u;
constexpr unsigned kDppV2TileLarge = 128u;
constexpr unsigned kDppV2LargeMinTokens = 257u;

#ifdef __HIPCC__
__host__ __device__ __forceinline__
#else
inline
#endif
constexpr unsigned group(unsigned lane) {
    return lane ^ (lane >> 1);
}

#ifdef __HIPCC__
__host__ __device__ __forceinline__
#else
inline
#endif
constexpr unsigned inv_group(unsigned g) {
    unsigned x = g;
    x ^= x >> 2;
    x ^= x >> 1;
    return x;
}

struct SoftmaxStep {
    float arg;
    bool rise;
    bool rise_nonfinite;
};

#ifdef __HIPCC__
__host__ __device__ __forceinline__
#else
inline
#endif
SoftmaxStep prepare(float &peak, float dot) {
    // Keep exact original operation order under -fno-fast-math -ffp-contract=off:
    // sc = dot * 0.125f, nm = fmaxf(peak, sc), then either peak - nm or sc - nm.
    float sc = dot * 0.125f;
    bool rise = (sc > peak) || (peak != peak);
    float nm = fmaxf(peak, sc);
    float arg = rise ? (peak - nm) : (sc - nm);
    peak = nm;
#ifdef __HIP_DEVICE_COMPILE__
    bool nonfin = rise && !isfinite(nm);
#else
    bool nonfin = rise && !std::isfinite(nm);
#endif
    return {arg, rise, nonfin};
}

constexpr bool use_large_tile(uint32_t n_tokens) {
    return n_tokens >= kDppV2LargeMinTokens;
}

inline bool parse_flag_01(const char *name, uint32_t &out) {
    out = 0;
    const char *v = std::getenv(name);
    if (!v) return true;
    const char *end = v + std::strlen(v);
    uint32_t parsed = 0;
    auto r = std::from_chars(v, end, parsed);
    if (r.ec != std::errc{} || r.ptr != end || parsed > 1u) return false;
    out = parsed;
    return true;
}

} // namespace vision_order

namespace ops {
void vision_attention_dpp_v2(const uint16_t *qkv, uint16_t *out, uint32_t n_tokens);
void vision_attention_dpp_v2_slice(const uint16_t *qkv, uint16_t *out, uint32_t n_tokens,
                                   uint32_t head_off, uint32_t head_count,
                                   uint32_t q_tile_off, uint32_t q_tile_count);
} // namespace ops
} // namespace hmrt
