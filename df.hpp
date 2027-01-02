#pragma once
#include "kernels/hip/formats.hpp"
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace hmrt {
struct Engine;
}

namespace df {
// One synthetic prompt at a time, on the engine stream. Call reset before each new prompt.
bool init(hmrt::Engine &e, const char *path);
void reset();
// Host tokens include the anchor. Device features are [n-1, 5*3072], host out is [15].
bool propose(hmrt::Engine &e, const uint32_t *tokens, unsigned n, const float *features,
             uint32_t *out);
bool close(hmrt::Engine &e);

namespace detail {
constexpr unsigned D = 3072, F = 6144, H = 128, Q = 16 * H, KV = 2 * H, Layers = 5,
                   Features = 5 * D;
constexpr unsigned Block = 16, Vocab = 262144, Rank = 256, Top = 32, Dyn = 4 * (D / 16),
                   Limit = 700;

constexpr unsigned Shards = 64, Width = Vocab / Shards;
static_assert(Width <= 65536 && Shards * Top <= 65536);

#ifdef __HIPCC__
__host__ __device__
#endif
    inline unsigned rank_id(const uint32_t *chosen, unsigned id) {
    unsigned pos = 0;
    for (unsigned j = 0; j < Top; ++j) pos += chosen[j] < id;
    return pos;
}

#ifdef __HIPCC__
__host__ __device__
#endif
    inline float transition(const uint16_t *prev, const uint16_t *next, const float *gate,
                            unsigned anchor, unsigned id, unsigned row, unsigned lane) {
    float dot = 0;
    for (unsigned d = lane; d < Rank; d += 32) {
        float a = hm::expand(prev[anchor * Rank + d]) * gate[(row + 1) * Rank + d];
        dot = fmaf(a, hm::expand(next[id * Rank + d]), dot);
    }
    return dot;
}

inline unsigned reusable(const uint32_t *history, unsigned cached, const uint32_t *tokens,
                         unsigned prefix) {
    return prefix >= cached && !std::memcmp(history, tokens, cached * sizeof(uint32_t)) ? cached
                                                                                        : 0;
}

template <class T>
#ifdef __HIPCC__
__host__ __device__
#endif
    inline float convolution(const T *x, const uint16_t *base, const float *coeff, unsigned i,
                             unsigned side) {
    unsigned d = i % D;
    auto *dyn = coeff + (i / D) * Dyn + side * (Dyn / 2) + d / 16;
    base += side * 2 * D + d;
    auto value = [&](unsigned j) {
        if constexpr (std::is_same_v<T, uint16_t>)
            return hm::expand(x[j]);
        else
            return x[j];
    };
    float y = value(i) * (hm::expand(base[0]) + dyn[0]);
    if (i >= D) y += value(i - D) * (hm::expand(base[D]) + dyn[D / 16]);
    return y;
}

// Fixed RoPE inverse frequencies. Device powf uses an FP64 exponent extraction.
#ifdef __HIP_DEVICE_COMPILE__
static __device__ __constant__
#else
inline constexpr
#endif
    float frequency[H / 2] = {
        1.000000000e+00f, 8.659643234e-01f, 7.498942093e-01f, 6.493816316e-01f, 5.623413252e-01f,
        4.869675252e-01f, 4.216965034e-01f, 3.651741273e-01f, 3.162277660e-01f, 2.738419634e-01f,
        2.371373706e-01f, 2.053525026e-01f, 1.778279410e-01f, 1.539926526e-01f, 1.333521432e-01f,
        1.154781985e-01f, 1.000000000e-01f, 8.659643234e-02f, 7.498942093e-02f, 6.493816316e-02f,
        5.623413252e-02f, 4.869675252e-02f, 4.216965034e-02f, 3.651741273e-02f, 3.162277660e-02f,
        2.738419634e-02f, 2.371373706e-02f, 2.053525026e-02f, 1.778279410e-02f, 1.539926526e-02f,
        1.333521432e-02f, 1.154781985e-02f, 1.000000000e-02f, 8.659643234e-03f, 7.498942093e-03f,
        6.493816316e-03f, 5.623413252e-03f, 4.869675252e-03f, 4.216965034e-03f, 3.651741273e-03f,
        3.162277660e-03f, 2.738419634e-03f, 2.371373706e-03f, 2.053525026e-03f, 1.778279410e-03f,
        1.539926526e-03f, 1.333521432e-03f, 1.154781985e-03f, 1.000000000e-03f, 8.659643234e-04f,
        7.498942093e-04f, 6.493816316e-04f, 5.623413252e-04f, 4.869675252e-04f, 4.216965034e-04f,
        3.651741273e-04f, 3.162277660e-04f, 2.738419634e-04f, 2.371373706e-04f, 2.053525026e-04f,
        1.778279410e-04f, 1.539926526e-04f, 1.333521432e-04f, 1.154781985e-04f};

// Exactly the pinned safetensors layout, including its length field and padded JSON.
// Native row-major BF16 storage. df_test checks all names, shapes and offsets.
struct Layer {
    uint16_t attn_base[4 * D], attn_proj[Dyn * D], input_norm[D];
    uint16_t down[D * F], gate[F * D], up[F * D];
    uint16_t ffn_base[4 * D], ffn_proj[Dyn * D], ffn_norm[D];
    uint16_t kn[H], k[KV * D], o[D * Q], qn[H], q[Q * D], v[KV * D];
};
struct Model {
    uint8_t header[8816];
    uint16_t selector[Rank * D], prev[Vocab * Rank], next[Vocab * Rank];
    uint16_t fc[D * Features], hidden_norm[D];
    Layer layers[Layers];
    uint16_t norm[D];
};
static_assert(sizeof(Model) == 1119685744);
} // namespace detail
} // namespace df
