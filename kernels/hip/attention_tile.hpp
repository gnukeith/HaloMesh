#pragma once
#include "common.hpp"
#include "pages.hpp"

namespace hm {
hm_status_t launch_attention_prefill(hm_context c, hm_attention p);

__device__ inline float2 rotate(float2 x, float s, float c) {
    return {expand(bf16(x.x * c - x.y * s)), expand(bf16(x.y * c + x.x * s))};
}

__device__ inline int visible(hm_attention p, unsigned r, unsigned i, unsigned *err) {
    int k = attention_index(p, r, i);
    if (k < -1) {
        reject(err, HM_INVALID_ARGUMENT);
        return -1;
    }
    return k;
}

__device__ __forceinline__ void decode_latent_into(BfFragment &dst, const uint8_t *row, unsigned c,
                                                   unsigned *err) {
    LatentFragment f;
    if (!decode_latent_fragment(row, c, f)) reject(err);
    __builtin_memcpy(&dst, f.v, sizeof(dst));
}

} // namespace hm
