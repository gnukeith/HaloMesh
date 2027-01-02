#pragma once
#include "common.hpp"
#include "grouped.hpp"

namespace hm {
// One wave owns a row. Bias participates only in selection. The winner's
// unadjusted score participates in the sum in descending selection order.
template <bool Bucket, unsigned TopK = 6>
__device__ __forceinline__ void route_row(const float *x, const float *bias, unsigned *ids,
                                          float *weights, unsigned *counts, unsigned r,
                                          unsigned experts, float *raw, unsigned *err,
                                          bool rounded = false) {
    static_assert(TopK >= 1 && TopK <= 8);
    unsigned lane = threadIdx.x % 32;
    float score[16];
#pragma unroll
    for (unsigned i = 0; i < 16; i++) {
        unsigned e = lane + i * 32;
        score[i] = -INFINITY;
        if (e < experts) {
            float z = x[size_t(r) * experts + e];
            float b = bias[e];
            if (!isfinite(z) || !isfinite(b)) {
                reject(err);
                z = b = 0;
            }
            float v = sqrtf(softplus(z));
            raw[e] = v;
            score[i] = v + b;
        }
    }
    __builtin_amdgcn_wave_barrier();
    float total = 0, mine = 0;
    for (unsigned slot = 0; slot < TopK; slot++) {
        float best = -INFINITY;
        unsigned id = UINT32_MAX;
#pragma unroll
        for (unsigned i = 0; i < 16; i++) {
            if (score[i] > best) {
                best = score[i];
                id = lane + i * 32;
            }
        }
        float high = maximum<32>(best);
        unsigned chosen = best == high ? id : UINT32_MAX;
        chosen = min(chosen, exchange<16>(chosen));
        chosen = min(chosen, exchange<8>(chosen));
        chosen = min(chosen, exchange<4>(chosen));
        chosen = min(chosen, exchange<2>(chosen));
        chosen = min(chosen, exchange<1>(chosen));
        float value = raw[chosen];
        total += value;
        if (lane == slot) {
            ids[r * TopK + slot] = chosen;
            if constexpr (Bucket) atomicAdd(counts + chosen, 1u);
            mine = value;
        }
#pragma unroll
        for (unsigned i = 0; i < 16; i++)
            if (lane + i * 32 == chosen) score[i] = -INFINITY;
    }
    if (lane < TopK) weights[r * TopK + lane] = route_weight(mine, total, rounded);
}
} // namespace hm
