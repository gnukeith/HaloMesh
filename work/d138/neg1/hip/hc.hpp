#pragma once
#include "formats.hpp"

namespace hm {
// Short batches can afford a wave for each 256 channels. Larger batches
// keep the eight-wave loop so more rows can reside on a processor at once.
constexpr unsigned hc_threads(unsigned rows, unsigned width) {
    return rows <= 32 && width > 2048 ? 32 * ((width + 255) / 256) : 256;
}

#ifdef __HIPCC__
#define HM_HC __host__ __device__ __forceinline__
#else
#define HM_HC inline
#endif

// The original post expression rounds stream 1's product first. Retain
// that order explicitly and round each new stream before collapse.
HM_HC uint16_t hc_post(const float *p, unsigned h, uint16_t x, uint16_t a, uint16_t b,
                       uint16_t c, uint16_t d) {
    float v = fmaf(p[8 + h], expand(a), p[12 + h] * expand(b));
    v = fmaf(p[16 + h], expand(c), v);
    v = fmaf(p[20 + h], expand(d), v);
    return bf16(fmaf(p[4 + h], expand(x), v));
}
HM_HC uint16_t hc_collapse(const float *p, uint16_t a, uint16_t b, uint16_t c, uint16_t d) {
    float v = fmaf(p[0], expand(a), p[1] * expand(b));
    v = fmaf(p[2], expand(c), v);
    return bf16(fmaf(p[3], expand(d), v));
}
#undef HM_HC
} // namespace hm
