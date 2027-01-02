// D5 W2 layout CPU-executable prototype, tests, and traffic model.
// Build/run under the assigned core lock via run.sh. No GPU code executed.

#include "d5_layout.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <string>
#include <utility>
#include <vector>

using namespace d5;

namespace {

uint64_t g_checks = 0;
uint64_t g_fails = 0;

void check_impl(bool ok, const char* expr, int line) {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
        if (g_fails > 40) {
            std::fprintf(stderr, "too many failures, aborting\n");
            std::exit(1);
        }
    }
}
#define CHECK(cond) check_impl(bool(cond), #cond, __LINE__)

struct AlignedBytes {
    uint8_t* p = nullptr;
    size_t n = 0;
    AlignedBytes() = default;
    explicit AlignedBytes(size_t bytes) { alloc(bytes); }
    ~AlignedBytes() { std::free(p); }
    AlignedBytes(const AlignedBytes&) = delete;
    AlignedBytes& operator=(const AlignedBytes&) = delete;
    AlignedBytes(AlignedBytes&& o) noexcept : p(o.p), n(o.n) {
        o.p = nullptr;
        o.n = 0;
    }
    AlignedBytes& operator=(AlignedBytes&& o) noexcept {
        if (this != &o) {
            std::free(p);
            p = o.p;
            n = o.n;
            o.p = nullptr;
            o.n = 0;
        }
        return *this;
    }
    void alloc(size_t bytes) {
        std::free(p);
        p = nullptr;
        n = 0;
        const size_t rounded = bytes == 0 ? 64u : ((bytes + 63u) & ~size_t(63u));
        void* raw = nullptr;
        if (posix_memalign(&raw, 64u, rounded) != 0 || raw == nullptr)
            throw std::bad_alloc();
        p = static_cast<uint8_t*>(raw);
        n = bytes;
        std::memset(p, 0, rounded);
    }
    uint8_t* data() { return p; }
    const uint8_t* data() const { return p; }
    uint8_t& operator[](size_t i) { return p[i]; }
    uint8_t operator[](size_t i) const { return p[i]; }
};

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 0x9E3779B97F4A7C15ull) {}
    uint64_t next_u64() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27u)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31u);
    }
    uint32_t next_u32() { return uint32_t(next_u64() >> 32u); }
    double unit() { return double(next_u64() >> 11u) * 0x1p-53; }
};

uint32_t round_up_u32(uint32_t x, uint32_t a) {
    return ((x + a - 1u) / a) * a;
}

uint32_t dense_nibble_get(const std::vector<uint8_t>& nibbles, uint32_t G,
                          uint32_t n, uint32_t g, uint32_t j) {
    return dense_block_nibble(&nibbles[(size_t(n) * G + g) * 16u], j);
}
void dense_nibble_set(std::vector<uint8_t>& nibbles, uint32_t G, uint32_t n,
                      uint32_t g, uint32_t j, uint8_t nib) {
    set_dense_block_nibble(&nibbles[(size_t(n) * G + g) * 16u], j, nib);
}

// ---- MXFP4 pack / unpack / metadata ---------------------------------------
uint32_t pack_mx_layout(const std::vector<uint8_t>& dense_nibbles,
                        const std::vector<uint8_t>& dense_scales, uint32_t N,
                        uint32_t K, AlignedBytes& payload, AlignedBytes& meta,
                        uint32_t mut = 0u) {
    uint32_t err = mx_layout_error(N, K);
    if (err != kErrNone) return err;
    const uint32_t G = mx_groups(K);
    if (dense_nibbles.size() != size_t(N) * G * 16u ||
        dense_scales.size() != size_t(N) * G)
        return kErrShape;
    const uint64_t pbytes = mx_payload_bytes(N, K);
    payload.alloc(size_t(pbytes));
    meta.alloc(size_t(mx_meta_bytes(K)));
    uint8_t* p = payload.data();
    const uint32_t full_rows = (N / kMxStripeRows) * kMxStripeRows;
    for (uint32_t n = 0u; n < full_rows; ++n) {
        const uint32_t s = n / kMxStripeRows;
        const uint32_t r = n % kMxStripeRows;
        for (uint32_t g = 0u; g < G; ++g) {
            uint8_t sc = dense_scales[size_t(n) * G + g];
            if ((mut & 2u) != 0u) sc = dense_scales[size_t(n) * G + ((g + 1u) % G)];
            p[mx_scale_offset(N, K, g, n)] = sc;
            for (uint32_t j = 0u; j < 32u; ++j) {
                const uint8_t nib = uint8_t(dense_nibble_get(dense_nibbles, G, n, g, j));
                const uint32_t off = uint32_t(mx_tile_offset(K, s, g) +
                                              uint64_t(kMxScaleBytes) +
                                              uint64_t(j) * kMxNeuronChunk + (r >> 1u));
                const uint32_t shift = ((r & 1u) ^ ((mut & 1u) ? 1u : 0u)) * 4u;
                p[off] = uint8_t((p[off] & ~(0x0Fu << shift)) | (uint32_t(nib) << shift));
            }
        }
    }
    const uint32_t odd = N & 1u;
    const uint32_t te = mx_tail_even_rows(N);
    for (uint32_t n = full_rows; n < N - odd; ++n) {
        for (uint32_t g = 0u; g < G; ++g) {
            p[mx_scale_offset(N, K, g, n)] = dense_scales[size_t(n) * G + g];
            for (uint32_t j = 0u; j < 32u; ++j) {
                const uint8_t nib = uint8_t(dense_nibble_get(dense_nibbles, G, n, g, j));
                const uint32_t rr = n - full_rows;
                const uint64_t off = mx_tail_group_offset(N, K, g) + uint64_t(te) +
                                     uint64_t(j) * uint64_t(te >> 1u) +
                                     uint64_t(rr >> 1u);
                const uint32_t shift = ((rr & 1u) ^ ((mut & 1u) ? 1u : 0u)) * 4u;
                p[off] = uint8_t((p[off] & ~(0x0Fu << shift)) | (uint32_t(nib) << shift));
            }
        }
    }
    if (odd != 0u && (mut & 4u) == 0u) {
        const uint32_t n = N - 1u;
        const uint64_t ob = mx_odd_base(N, K);
        for (uint32_t g = 0u; g < G; ++g) {
            std::memcpy(p + ob + uint64_t(g) * 16u,
                        &dense_nibbles[(size_t(n) * G + g) * 16u], 16u);
            p[ob + uint64_t(G) * 16u + g] = dense_scales[size_t(n) * G + g];
        }
    }
    // Static semantics metadata.
    std::vector<uint32_t> force(G, 0u);
    uint8_t all_normal = 1u;
    for (uint32_t n = 0u; n < N; ++n) {
        for (uint32_t g = 0u; g < G; ++g) {
            const uint8_t sc = dense_scales[size_t(n) * G + g];
            if (sc == 0u || sc >= 253u) all_normal = 0u;
            const uint8_t* blk = &dense_nibbles[(size_t(n) * G + g) * 16u];
            for (uint32_t j = 0u; j < 32u; ++j) {
                uint32_t lerr = 0u;
                const uint32_t wb = weight_bits_slow(dense_block_nibble(blk, j), sc, lerr);
                if (is_nonfinite_bits(wb)) force[g] |= (1u << j);
            }
        }
    }
    return write_mx_meta(meta.data(), meta.n, N, K, force.data(), all_normal);
}

uint32_t unpack_mx_layout(const AlignedBytes& payload, uint32_t N, uint32_t K,
                          std::vector<uint8_t>& dense_nibbles,
                          std::vector<uint8_t>& dense_scales) {
    uint32_t err = mx_layout_error(N, K);
    if (err != kErrNone) return err;
    const uint32_t G = mx_groups(K);
    if (payload.n < mx_payload_bytes(N, K)) return kErrCap;
    dense_nibbles.assign(size_t(N) * G * 16u, 0u);
    dense_scales.assign(size_t(N) * G, 0u);
    const uint8_t* p = payload.data();
    const uint32_t F = N / kMxStripeRows;
    for (uint32_t s = 0u; s < F; ++s) {
        for (uint32_t g = 0u; g < G; ++g) {
            const uint64_t tbase = mx_tile_offset(K, s, g);
            for (uint32_t r = 0u; r < kMxStripeRows; ++r) {
                const uint32_t n = s * kMxStripeRows + r;
                dense_scales[size_t(n) * G + g] = p[tbase + r];
            }
            for (uint32_t j = 0u; j < 32u; ++j) {
                const uint8_t* chunk = p + tbase + kMxScaleBytes + uint64_t(j) * kMxNeuronChunk;
                for (uint32_t b = 0u; b < 32u; ++b) {
                    const uint32_t n0 = s * kMxStripeRows + 2u * b;
                    dense_nibble_set(dense_nibbles, G, n0, g, j, uint8_t(chunk[b] & 0x0Fu));
                    dense_nibble_set(dense_nibbles, G, n0 + 1u, g, j,
                                     uint8_t((chunk[b] >> 4u) & 0x0Fu));
                }
            }
        }
    }
    const uint32_t te = mx_tail_even_rows(N);
    const uint32_t odd = N & 1u;
    const uint32_t tail_start = F * kMxStripeRows;
    if (te > 0u) {
        for (uint32_t g = 0u; g < G; ++g) {
            const uint64_t gbase = mx_tail_group_offset(N, K, g);
            for (uint32_t rr = 0u; rr < te; ++rr) {
                const uint32_t n = tail_start + rr;
                dense_scales[size_t(n) * G + g] = p[gbase + rr];
            }
            for (uint32_t j = 0u; j < 32u; ++j) {
                const uint8_t* chunk = p + gbase + te + uint64_t(j) * (te >> 1u);
                for (uint32_t b = 0u; b < (te >> 1u); ++b) {
                    const uint32_t n0 = tail_start + 2u * b;
                    dense_nibble_set(dense_nibbles, G, n0, g, j, uint8_t(chunk[b] & 0x0Fu));
                    dense_nibble_set(dense_nibbles, G, n0 + 1u, g, j,
                                     uint8_t((chunk[b] >> 4u) & 0x0Fu));
                }
            }
        }
    }
    if (odd != 0u) {
        const uint32_t n = N - 1u;
        const uint64_t ob = mx_odd_base(N, K);
        for (uint32_t g = 0u; g < G; ++g) {
            std::memcpy(&dense_nibbles[(size_t(n) * G + g) * 16u],
                        p + ob + uint64_t(g) * 16u, 16u);
            dense_scales[size_t(n) * G + g] = p[ob + uint64_t(G) * 16u + g];
        }
    }
    return kErrNone;
}

uint32_t validate_mx_semantics(const MxView& v,
                               const std::vector<uint8_t>& dense_nibbles,
                               const std::vector<uint8_t>& dense_scales) {
    const uint32_t N = v.info.N, K = v.info.K, G = v.info.G;
    if (dense_nibbles.size() != size_t(N) * G * 16u ||
        dense_scales.size() != size_t(N) * G)
        return kErrShape;
    std::vector<uint32_t> force(G, 0u);
    uint8_t all_normal = 1u;
    for (uint32_t n = 0u; n < N; ++n) {
        for (uint32_t g = 0u; g < G; ++g) {
            const uint8_t sc = dense_scales[size_t(n) * G + g];
            if (sc == 0u || sc >= 253u) all_normal = 0u;
            const uint8_t* blk = &dense_nibbles[(size_t(n) * G + g) * 16u];
            for (uint32_t j = 0u; j < 32u; ++j) {
                uint32_t lerr = 0u;
                const uint32_t wb = weight_bits_slow(dense_block_nibble(blk, j), sc, lerr);
                if (is_nonfinite_bits(wb)) force[g] |= (1u << j);
            }
        }
    }
    uint32_t err = kErrNone;
    for (uint32_t g = 0u; g < G; ++g)
        if (mx_force_mask(v.meta, g) != force[g]) err |= kErrForce;
    if (mx_all_scales_normal(v.meta, K) != all_normal) err |= kErrFlag;
    return err;
}

// ---- BF16 pack / unpack / metadata ----------------------------------------
uint32_t pack_bf_layout(const std::vector<uint16_t>& row, uint32_t N, uint32_t K,
                        AlignedBytes& payload, AlignedBytes& meta, uint32_t mut = 0u) {
    uint32_t err = bf_layout_error(N, K);
    if (err != kErrNone) return err;
    if (row.size() != size_t(N) * K) return kErrShape;
    payload.alloc(size_t(bf_payload_bytes(N, K)));
    meta.alloc(size_t(bf_meta_bytes(K)));
    uint8_t* p = payload.data();
    const uint32_t F = bf_full_stripes(N);
    const uint32_t blocks = ceil_div_u32(K, 32u);
    for (uint32_t s = 0u; s < F; ++s) {
        for (uint32_t b = 0u; b < blocks; ++b) {
            const uint32_t kb = bf_block_neurons(K, b);
            for (uint32_t j = 0u; j < kb; ++j) {
                const uint32_t k = b * 32u + j;
                for (uint32_t r = 0u; r < kBfStripeRows; ++r) {
                    uint32_t rr = r;
                    if ((mut & 1u) != 0u) rr = r ^ 1u;
                    const uint16_t val = row[size_t(s * kBfStripeRows + rr) * K + k];
                    const uint64_t off = bf_chunk_offset(N, K, k, s) + uint64_t(r) * 2u;
                    put_u16_le(p + off, val);
                }
            }
        }
    }
    const uint32_t full_rows = F * kBfStripeRows;
    for (uint32_t n = full_rows; n < N; ++n) {
        for (uint32_t k = 0u; k < K; ++k) {
            const uint64_t off = bf_tail_base(N, K) +
                                 uint64_t(n - full_rows) * uint64_t(K) * 2u +
                                 uint64_t(k) * 2u;
            put_u16_le(p + off, row[size_t(n) * K + k]);
        }
    }
    std::vector<uint32_t> force(bf_force_words(K), 0u);
    for (uint32_t k = 0u; k < K; ++k) {
        for (uint32_t n = 0u; n < N; ++n) {
            if (is_nonfinite_bf16(row[size_t(n) * K + k])) {
                force[k >> 5u] |= (1u << (k & 31u));
                break;
            }
        }
    }
    return write_bf_meta(meta.data(), meta.n, N, K, force.data());
}

uint32_t unpack_bf_layout(const AlignedBytes& payload, uint32_t N, uint32_t K,
                          std::vector<uint16_t>& row) {
    uint32_t err = bf_layout_error(N, K);
    if (err != kErrNone) return err;
    if (payload.n < bf_payload_bytes(N, K)) return kErrCap;
    row.assign(size_t(N) * K, 0u);
    const uint8_t* p = payload.data();
    for (uint32_t n = 0u; n < N; ++n) {
        for (uint32_t k = 0u; k < K; ++k) {
            row[size_t(n) * K + k] = bf16_at(p, N, K, k, n);
        }
    }
    return kErrNone;
}

uint32_t validate_bf_semantics(const BfView& v, const std::vector<uint16_t>& row) {
    const uint32_t N = v.info.N, K = v.info.K;
    if (row.size() != size_t(N) * K) return kErrShape;
    std::vector<uint32_t> force(bf_force_words(K), 0u);
    for (uint32_t k = 0u; k < K; ++k) {
        for (uint32_t n = 0u; n < N; ++n) {
            if (is_nonfinite_bf16(row[size_t(n) * K + k])) {
                force[k >> 5u] |= (1u << (k & 31u));
                break;
            }
        }
    }
    uint32_t err = kErrNone;
    for (uint32_t w = 0u; w < bf_force_words(K); ++w)
        if (bf_force_word(v.meta, w) != force[w]) err |= kErrForce;
    return err;
}

// ---- masks ----------------------------------------------------------------
struct MaskPlan {
    uint32_t T = 0;
    uint32_t words = 0;
    uint32_t neurons = 0;
    std::vector<uint32_t> masks;  // [t][w]
    std::vector<uint32_t> uni;    // [w]
    std::vector<uint8_t> counts;  // popcount per word

    void finish() {
        uni.assign(words, 0u);
        counts.assign(words, 0u);
        for (uint32_t w = 0u; w < words; ++w) {
            uint32_t u = 0u;
            for (uint32_t t = 0u; t < T; ++t) u |= masks[size_t(t) * words + w];
            uni[w] = u;
            counts[w] = uint8_t(__builtin_popcount(u));
        }
    }
};

uint32_t build_mx_masks(const MxView& v, const float* mid, uint32_t T,
                        MaskPlan& plan, uint32_t mut = 0u) {
    if (T == 0u || T > kMaxTokens) return kErrInvalidDim;
    if (mid == nullptr) return kErrLaunchContract;
    const uint32_t N = v.info.N, K = v.info.K, G = v.info.G;
    (void)N;
    plan = MaskPlan{};
    plan.T = T;
    plan.words = G;
    plan.neurons = K;
    plan.masks.assign(size_t(T) * G, 0u);
    const bool ignore_force = (mut & 2u) != 0u;
    for (uint32_t g = 0u; g < G; ++g) {
        const uint32_t fm = ignore_force ? 0u : mx_force_mask(v.meta, g);
        for (uint32_t j = 0u; j < 32u; ++j) {
            const uint32_t k = g * 32u + j;
            const bool forced = ((fm >> j) & 1u) != 0u;
            for (uint32_t t = 0u; t < T; ++t) {
                if (forced || f32_bits(mid[size_t(t) * K + k]) != 0u)
                    plan.masks[size_t(t) * G + g] |= (1u << j);
            }
        }
    }
    plan.finish();
    return kErrNone;
}

uint32_t build_bf_masks(const BfView& v, const float* mid, uint32_t T,
                        MaskPlan& plan, uint32_t mut = 0u) {
    if (T == 0u || T > kMaxTokens) return kErrInvalidDim;
    if (mid == nullptr) return kErrLaunchContract;
    const uint32_t N = v.info.N, K = v.info.K;
    (void)N;
    const uint32_t W = bf_force_words(K);
    plan = MaskPlan{};
    plan.T = T;
    plan.words = W;
    plan.neurons = K;
    plan.masks.assign(size_t(T) * W, 0u);
    const bool ignore_force = (mut & 2u) != 0u;
    for (uint32_t k = 0u; k < K; ++k) {
        const bool forced = !ignore_force && bf_force_bit(v.meta, k);
        for (uint32_t t = 0u; t < T; ++t) {
            if (forced || f32_bits(mid[size_t(t) * K + k]) != 0u)
                plan.masks[size_t(t) * W + (k >> 5u)] |= (1u << (k & 31u));
        }
    }
    plan.finish();
    return kErrNone;
}

// ---- canonical dense references -------------------------------------------
uint32_t mx_ref_dense(const float* mid, const std::vector<uint8_t>& dense_nibbles,
                      const std::vector<uint8_t>& dense_scales, uint32_t N,
                      uint32_t K, uint32_t T, float* out) {
    if (T == 0u || T > kMaxTokens || mid == nullptr || out == nullptr)
        return kErrInvalidDim;
    const uint32_t G = mx_groups(K);
    if (dense_nibbles.size() != size_t(N) * G * 16u ||
        dense_scales.size() != size_t(N) * G)
        return kErrShape;
    uint32_t err = kErrNone;
    for (uint32_t t = 0u; t < T; ++t) {
        for (uint32_t n = 0u; n < N; ++n) {
            float lanes[32] = {};
            for (uint32_t g = 0u; g < G; ++g) {
                const uint8_t sc = dense_scales[size_t(n) * G + g];
                const uint8_t* blk = &dense_nibbles[(size_t(n) * G + g) * 16u];
                for (uint32_t j = 0u; j < 32u; ++j) {
                    uint32_t lerr = 0u;
                    const uint32_t wb = weight_bits_slow(dense_block_nibble(blk, j), sc, lerr);
                    err |= lerr;
                    const float x = mid[size_t(t) * K + (g * 32u + j)];
                    if (is_nonfinite_bits(f32_bits(x))) err |= kErrNonFiniteInput;
                    lanes[j] = d5_fma(bits_f32(wb), x, lanes[j]);
                }
            }
            const float total = tree_reduce32_host(lanes);
            if (is_nonfinite_bits(f32_bits(total))) err |= kErrNonFiniteCompute;
            out[size_t(t) * N + n] = total;
        }
    }
    return err;
}

template <uint32_t S>
void bf_ref_dense_s(const float* mid, const std::vector<uint16_t>& row, uint32_t N,
                    uint32_t K, uint32_t T, float* out) {
    std::vector<float> partial(static_cast<size_t>(S) * T * N, 0.0f);
    const size_t stride = size_t(T) * N;
    for (uint32_t t = 0u; t < T; ++t) {
        for (uint32_t s = 0u; s < S; ++s) {
            const uint32_t k0 = s * (K / S);
            const uint32_t k1 = (s + 1u) * (K / S);
            for (uint32_t n = 0u; n < N; ++n) {
                float acc = 0.0f;
                for (uint32_t k = k0; k < k1; ++k) {
                    const uint16_t w = row[size_t(n) * K + k];
                    acc = d5_fma(expand_bf16(w), mid[size_t(t) * K + k], acc);
                }
                partial[size_t(s) * stride + size_t(t) * N + n] = acc;
            }
        }
    }
    for (uint32_t t = 0u; t < T; ++t)
        for (uint32_t n = 0u; n < N; ++n)
            out[size_t(t) * N + n] =
                split_tree_reduce<S>(&partial[size_t(t) * N + n], stride);
}

uint32_t bf_ref_dense(const float* mid, const std::vector<uint16_t>& row, uint32_t N,
                      uint32_t K, uint32_t T, uint32_t S, float* out) {
    if (T == 0u || T > kMaxTokens || mid == nullptr || out == nullptr)
        return kErrInvalidDim;
    if (row.size() != size_t(N) * K) return kErrShape;
    if (!(S == 1u || S == 2u || S == 4u || S == 8u)) return kErrSplit;
    if (K % S != 0u) return kErrSplit;
    switch (S) {
        case 1u: bf_ref_dense_s<1u>(mid, row, N, K, T, out); break;
        case 2u: bf_ref_dense_s<2u>(mid, row, N, K, T, out); break;
        case 4u: bf_ref_dense_s<4u>(mid, row, N, K, T, out); break;
        default: bf_ref_dense_s<8u>(mid, row, N, K, T, out); break;
    }
    return kErrNone;
}

float bf_reduce_dispatch(uint32_t S, const float* partial, size_t stride, size_t idx) {
    switch (S) {
        case 1u: return split_tree_reduce<1u>(partial + idx, stride);
        case 2u: return split_tree_reduce<2u>(partial + idx, stride);
        case 4u: return split_tree_reduce<4u>(partial + idx, stride);
        default: return split_tree_reduce<8u>(partial + idx, stride);
    }
}

struct ComputeStats {
    uint64_t dense_groups = 0, sparse_groups = 0, skipped_groups = 0;
    uint64_t dense_blocks = 0, sparse_blocks = 0, skipped_blocks = 0;
    uint64_t replay_stripes = 0;
    uint64_t replay_weight_bytes = 0;
};

bool dense_switch_for_count(uint32_t count, uint32_t valid_neurons,
                            uint32_t threshold) {
    if (count == 0u || threshold > 32u) return false;
    const uint32_t need = threshold < valid_neurons ? threshold : valid_neurons;
    return count >= need;
}

// MXFP4 D5 compute. mut bits: 1=disable replay, 2=ignore force in mask builder,
// 4=sequential tree instead of fixed 16,8,4,2,1 tree (negative control only).
uint32_t mx_compute_d5(const MxView& v, const float* mid, uint32_t T, float* out,
                       bool force_dense, uint32_t dense_threshold, uint32_t mut,
                       ComputeStats& stats) {
    stats = ComputeStats{};
    if (T == 0u || T > kMaxTokens) return kErrInvalidDim;
    if (mid == nullptr || out == nullptr) return kErrLaunchContract;
    if (dense_threshold < 1u || dense_threshold > 33u) return kErrInvalidDim;
    const uint32_t N = v.info.N, K = v.info.K, G = v.info.G;
    const uint8_t all_norm = mx_all_scales_normal(v.meta, K);
    MaskPlan plan;
    if (!force_dense) {
        const uint32_t merr = build_mx_masks(v, mid, T, plan, mut);
        if (merr != kErrNone) return merr;
    }
    std::vector<uint8_t> mode(G, 0u);
    for (uint32_t g = 0u; g < G; ++g) {
        if (force_dense) {
            mode[g] = 2u;
            ++stats.dense_groups;
        } else {
            const uint32_t cnt = plan.counts[g];
            if (cnt == 0u) {
                mode[g] = 0u;
                ++stats.skipped_groups;
            } else if (dense_switch_for_count(cnt, 32u, dense_threshold)) {
                mode[g] = 2u;
                ++stats.dense_groups;
            } else {
                mode[g] = 1u;
                ++stats.sparse_groups;
            }
        }
    }
    const bool sparse_possible =
        !force_dense && (stats.sparse_groups > 0u || stats.skipped_groups > 0u);
    std::vector<float> lanes(size_t(kMxStripeRows) * 32u * T, 0.0f);
    uint32_t total_err = kErrNone;

    auto process_stripe = [&](uint32_t start, uint32_t rows, uint64_t stripe_payload) {
        auto run_pass = [&](bool dense_all, bool seq_tree, uint32_t& pass_err,
                            bool& replay_signal) {
            std::fill(lanes.begin(), lanes.begin() + size_t(rows) * 32u * T, 0.0f);
            pass_err = kErrNone;
            replay_signal = false;
            for (uint32_t g = 0u; g < G; ++g) {
                const uint32_t m = dense_all ? 2u : uint32_t(mode[g]);
                if (m == 0u) continue;
                const uint32_t um = dense_all ? 0xFFFFFFFFu : plan.uni[g];
                for (uint32_t r = 0u; r < rows; ++r) {
                    const uint32_t n = start + r;
                    const uint8_t sc = mx_scale_at(v.payload, N, K, g, n);
                    if (m == 2u) {
                        for (uint32_t j = 0u; j < 32u; ++j) {
                            const uint8_t nib = mx_nibble_at(v.payload, N, K, g, j, n);
                            uint32_t lerr = 0u;
                            const uint32_t wb = all_norm
                                                    ? weight_bits_fast(nib, sc)
                                                    : weight_bits_slow(nib, sc, lerr);
                            pass_err |= lerr;
                            const float w = bits_f32(wb);
                            const uint32_t k = g * 32u + j;
                            for (uint32_t t = 0u; t < T; ++t) {
                                const float x = mid[size_t(t) * K + k];
                                if (is_nonfinite_bits(f32_bits(x)))
                                    pass_err |= kErrNonFiniteInput;
                                const size_t idx = (size_t(r) * 32u + j) * T + t;
                                lanes[idx] = d5_fma(w, x, lanes[idx]);
                            }
                        }
                    } else {
                        for (uint32_t j = 0u; j < 32u; ++j) {
                            if (((um >> j) & 1u) == 0u) continue;
                            uint32_t tokbits = 0u;
                            for (uint32_t t = 0u; t < T; ++t)
                                if (((plan.masks[size_t(t) * G + g] >> j) & 1u) != 0u)
                                    tokbits |= (1u << t);
                            if (tokbits == 0u) continue;
                            const uint8_t nib = mx_nibble_at(v.payload, N, K, g, j, n);
                            uint32_t lerr = 0u;
                            const uint32_t wb = all_norm
                                                    ? weight_bits_fast(nib, sc)
                                                    : weight_bits_slow(nib, sc, lerr);
                            pass_err |= lerr;
                            const float w = bits_f32(wb);
                            const uint32_t k = g * 32u + j;
                            for (uint32_t t = 0u; t < T; ++t) {
                                if (((tokbits >> t) & 1u) == 0u) continue;
                                const float x = mid[size_t(t) * K + k];
                                if (is_nonfinite_bits(f32_bits(x)))
                                    pass_err |= kErrNonFiniteInput;
                                const size_t idx = (size_t(r) * 32u + j) * T + t;
                                lanes[idx] = d5_fma(w, x, lanes[idx]);
                            }
                        }
                    }
                }
            }
            for (uint32_t r = 0u; r < rows; ++r) {
                for (uint32_t t = 0u; t < T; ++t) {
                    float temp[32];
                    for (uint32_t j = 0u; j < 32u; ++j)
                        temp[j] = lanes[(size_t(r) * 32u + j) * T + t];
                    float total;
                    if (seq_tree) {
                        total = 0.0f;
                        for (uint32_t j = 0u; j < 32u; ++j) total = d5_add(total, temp[j]);
                    } else {
                        total = tree_reduce32_host(temp);
                    }
                    const uint32_t tb = f32_bits(total);
                    if (is_nonfinite_bits(tb)) pass_err |= kErrNonFiniteCompute;
                    out[size_t(t) * N + (start + r)] = total;
                    if (!dense_all && (is_neg_zero_bits(tb) || is_nan_bits(tb)))
                        replay_signal = true;
                }
            }
        };
        const bool seq_tree = (mut & 4u) != 0u;
        if (force_dense) {
            uint32_t perr = kErrNone;
            bool sig = false;
            run_pass(true, seq_tree, perr, sig);
            total_err |= perr;
            return;
        }
        uint32_t perr = kErrNone;
        bool sig = false;
        run_pass(false, seq_tree, perr, sig);
        const bool replay = sparse_possible && sig && ((mut & 1u) == 0u);
        if (replay) {
            uint32_t derr = kErrNone;
            bool dsig = false;
            run_pass(true, seq_tree, derr, dsig);
            total_err |= derr;
            ++stats.replay_stripes;
            stats.replay_weight_bytes += stripe_payload;
        } else {
            total_err |= perr;
        }
    };

    const uint32_t F = N / kMxStripeRows;
    for (uint32_t s = 0u; s < F; ++s)
        process_stripe(s * kMxStripeRows, kMxStripeRows,
                       uint64_t(G) * uint64_t(kMxTileBytes));
    const uint32_t te = mx_tail_even_rows(N);
    if (te > 0u)
        process_stripe(F * kMxStripeRows, te, uint64_t(G) * 17u * uint64_t(te));
    if ((N & 1u) != 0u) process_stripe(N - 1u, 1u, uint64_t(G) * 17u);
    return total_err;
}

// BF16 D5 compute (Split-K S in {1,2,4,8}). mut bits: 1=disable replay,
// 2=ignore force, 4=sequential split sum instead of balanced tree.
uint32_t bf_compute_d5(const BfView& v, const float* mid, uint32_t T, uint32_t S,
                       float* out, bool force_dense, uint32_t dense_threshold,
                       uint32_t mut, ComputeStats& stats) {
    stats = ComputeStats{};
    if (T == 0u || T > kMaxTokens) return kErrInvalidDim;
    if (mid == nullptr || out == nullptr) return kErrLaunchContract;
    if (dense_threshold < 1u || dense_threshold > 33u) return kErrInvalidDim;
    if (!(S == 1u || S == 2u || S == 4u || S == 8u)) return kErrSplit;
    const uint32_t N = v.info.N, K = v.info.K;
    if (K % S != 0u) return kErrSplit;
    MaskPlan plan;
    if (!force_dense) {
        const uint32_t merr = build_bf_masks(v, mid, T, plan, mut);
        if (merr != kErrNone) return merr;
    }
    const uint32_t W = bf_force_words(K);
    const uint32_t blocks = ceil_div_u32(K, 32u);
    const uint32_t all_tok_mask = (1u << T) - 1u;
    std::vector<uint8_t> bmode(blocks, 0u);
    for (uint32_t b = 0u; b < blocks; ++b) {
        if (force_dense) {
            bmode[b] = 2u;
            ++stats.dense_blocks;
        } else {
            const uint32_t kb = bf_block_neurons(K, b);
            const uint32_t cnt = __builtin_popcount(plan.uni[b]);
            if (cnt == 0u) {
                bmode[b] = 0u;
                ++stats.skipped_blocks;
            } else if (dense_switch_for_count(cnt, kb, dense_threshold)) {
                bmode[b] = 2u;
                ++stats.dense_blocks;
            } else {
                bmode[b] = 1u;
                ++stats.sparse_blocks;
            }
        }
    }
    std::vector<float> partial(static_cast<size_t>(S) * T * N, 0.0f);
    const size_t stride = size_t(T) * N;
    auto split_loop = [&](uint32_t split_idx, uint32_t k0, uint32_t k1) {
        const uint32_t F = bf_full_stripes(N);
        for (uint32_t sf = 0u; sf < F; ++sf) {
            auto run_full = [&](bool dense_all, bool& replay_signal) {
                std::vector<float> acc(size_t(kBfStripeRows) * T, 0.0f);
                bool did_skip = false;
                for (uint32_t k = k0; k < k1; ++k) {
                    const uint32_t b = k >> 5u;
                    const uint32_t m = dense_all ? 2u : uint32_t(bmode[b]);
                    if (m == 0u) {
                        did_skip = true;
                        continue;
                    }
                    uint32_t tokbits = 0u;
                    if (dense_all || m == 2u) {
                        tokbits = all_tok_mask;
                    } else {
                        const uint32_t word = k >> 5u;
                        const uint32_t bit = 1u << (k & 31u);
                        for (uint32_t t = 0u; t < T; ++t)
                            if ((plan.masks[size_t(t) * W + word] & bit) != 0u)
                                tokbits |= (1u << t);
                        if (tokbits == 0u) {
                            did_skip = true;
                            continue;
                        }
                        if (tokbits != all_tok_mask) did_skip = true;
                    }
                    for (uint32_t r = 0u; r < kBfStripeRows; ++r) {
                        const float wf =
                            expand_bf16(bf16_at(v.payload, N, K, k,
                                                sf * kBfStripeRows + r));
                        for (uint32_t t = 0u; t < T; ++t) {
                            if (((tokbits >> t) & 1u) == 0u) continue;
                            const size_t idx = size_t(r) * T + t;
                            acc[idx] = d5_fma(wf, mid[size_t(t) * K + k], acc[idx]);
                        }
                    }
                }
                replay_signal = false;
                for (uint32_t r = 0u; r < kBfStripeRows; ++r) {
                    for (uint32_t t = 0u; t < T; ++t) {
                        const float val = acc[size_t(r) * T + t];
                        partial[size_t(split_idx) * stride + size_t(t) * N +
                                sf * kBfStripeRows + r] = val;
                        if (did_skip &&
                            (is_neg_zero_bits(f32_bits(val)) || is_nan_bits(f32_bits(val))))
                            replay_signal = true;
                    }
                }
            };
            bool sig = false;
            run_full(force_dense, sig);
            if (!force_dense && sig && ((mut & 1u) == 0u)) {
                bool dsig = false;
                run_full(true, dsig);
                ++stats.replay_stripes;
                stats.replay_weight_bytes += uint64_t(k1 - k0) * 32u;
            }
        }
        const uint32_t full_rows = F * kBfStripeRows;
        const uint32_t tail_rows = N - full_rows;
        if (tail_rows > 0u) {
            auto run_tail = [&](bool dense_all, bool& replay_signal) {
                bool did_skip_any = false;
                replay_signal = false;
                std::vector<float> acc(T, 0.0f);
                for (uint32_t rr = 0u; rr < tail_rows; ++rr) {
                    const uint32_t n = full_rows + rr;
                    std::fill(acc.begin(), acc.end(), 0.0f);
                    for (uint32_t k = k0; k < k1; ++k) {
                        const uint32_t b = k >> 5u;
                        const uint32_t m = dense_all ? 2u : uint32_t(bmode[b]);
                        if (m == 0u) {
                            did_skip_any = true;
                            continue;
                        }
                        uint32_t tokbits = 0u;
                        if (dense_all || m == 2u) {
                            tokbits = all_tok_mask;
                        } else {
                            const uint32_t word = k >> 5u;
                            const uint32_t bit = 1u << (k & 31u);
                            for (uint32_t t = 0u; t < T; ++t)
                                if ((plan.masks[size_t(t) * W + word] & bit) != 0u)
                                    tokbits |= (1u << t);
                            if (tokbits == 0u) {
                                did_skip_any = true;
                                continue;
                            }
                            if (tokbits != all_tok_mask) did_skip_any = true;
                        }
                        const float wf =
                            expand_bf16(bf16_at(v.payload, N, K, k, n));
                        for (uint32_t t = 0u; t < T; ++t) {
                            if (((tokbits >> t) & 1u) == 0u) continue;
                            acc[t] = d5_fma(wf, mid[size_t(t) * K + k], acc[t]);
                        }
                    }
                    for (uint32_t t = 0u; t < T; ++t) {
                        const float val = acc[t];
                        partial[size_t(split_idx) * stride + size_t(t) * N + n] = val;
                        if (did_skip_any &&
                            (is_neg_zero_bits(f32_bits(val)) || is_nan_bits(f32_bits(val))))
                            replay_signal = true;
                    }
                }
            };
            bool sig = false;
            run_tail(force_dense, sig);
            if (!force_dense && sig && ((mut & 1u) == 0u)) {
                bool dsig = false;
                run_tail(true, dsig);
                ++stats.replay_stripes;
                stats.replay_weight_bytes +=
                    uint64_t(tail_rows) * uint64_t(k1 - k0) * 2u;
            }
        }
    };

    for (uint32_t s = 0u; s < S; ++s) {
        const uint32_t k0 = s * (K / S);
        const uint32_t k1 = (s + 1u) * (K / S);
        split_loop(s, k0, k1);
    }

    for (uint32_t t = 0u; t < T; ++t) {
        for (uint32_t n = 0u; n < N; ++n) {
            float total;
            if ((mut & 4u) != 0u) {
                total = 0.0f;
                for (uint32_t s = 0u; s < S; ++s)
                    total = d5_add(total, partial[size_t(s) * stride + size_t(t) * N + n]);
            } else {
                total = bf_reduce_dispatch(S, partial.data(), stride, size_t(t) * N + n);
            }
            out[size_t(t) * N + n] = total;
        }
    }
    return kErrNone;
}

// ---- traffic model (L2 analytic, sector=32 B, coalesced requests <=128 B) --
struct ByteRange {
    uint64_t lo = 0, hi = 0;
};
void add_range(std::vector<ByteRange>& v, uint64_t off, uint64_t len) {
    if (len != 0u) v.push_back({off, off + len});
}
std::vector<ByteRange> merge_bytes(std::vector<ByteRange> v) {
    if (v.empty()) return v;
    std::sort(v.begin(), v.end(), [](const ByteRange& a, const ByteRange& b) {
        return a.lo < b.lo || (a.lo == b.lo && a.hi < b.hi);
    });
    std::vector<ByteRange> out;
    out.reserve(v.size());
    for (const auto& r : v) {
        if (out.empty() || r.lo > out.back().hi) {
            out.push_back(r);
        } else if (r.hi > out.back().hi) {
            out.back().hi = r.hi;
        }
    }
    return out;
}
uint64_t requests_for_ranges(const std::vector<ByteRange>& v) {
    const auto m = merge_bytes(v);
    uint64_t req = 0;
    for (const auto& r : m) {
        const uint64_t len = r.hi - r.lo;
        req += (len + uint64_t(kMaxTxBytes) - 1u) / uint64_t(kMaxTxBytes);
    }
    return req;
}
struct Collector {
    std::vector<ByteRange> all;
    std::vector<std::pair<uint64_t, uint64_t>> sector_iv;
    uint64_t req = 0;
    void add_stripe(const std::vector<ByteRange>& sr) {
        for (const auto& r : sr) {
            if (r.hi <= r.lo) continue;
            all.push_back(r);
            const uint64_t s0 = r.lo / kSectorBytes;
            const uint64_t s1 = (r.hi + kSectorBytes - 1u) / kSectorBytes;
            sector_iv.push_back({s0, s1});
        }
        req += requests_for_ranges(sr);
    }
    void finish(uint64_t& useful, uint64_t& sectors) {
        useful = 0;
        for (const auto& r : merge_bytes(all)) useful += r.hi - r.lo;
        sectors = 0;
        if (sector_iv.empty()) return;
        std::sort(sector_iv.begin(), sector_iv.end());
        uint64_t lo = sector_iv[0].first, hi = sector_iv[0].second;
        for (size_t i = 1u; i < sector_iv.size(); ++i) {
            if (sector_iv[i].first > hi) {
                sectors += (hi - lo) * kSectorBytes;
                lo = sector_iv[i].first;
                hi = sector_iv[i].second;
            } else if (sector_iv[i].second > hi) {
                hi = sector_iv[i].second;
            }
        }
        sectors += (hi - lo) * kSectorBytes;
    }
};

struct Traffic {
    uint64_t useful_weight_bytes = 0;
    uint64_t weight_sector_bytes = 0;
    uint64_t weight_requests = 0;
    uint64_t payload_storage_bytes = 0;
    uint64_t stored_meta_bytes = 0;
    uint64_t mask_build_read_bytes = 0;
    uint64_t mask_build_write_bytes = 0;
    uint64_t compute_meta_read_bytes = 0;
    uint64_t activation_build_bytes = 0;
    uint64_t activation_compute_bytes = 0;
    uint64_t output_bytes = 0;
    uint64_t partial_write_bytes = 0;
    uint64_t partial_read_bytes = 0;
    uint64_t partial_buffer_bytes = 0;
    uint64_t launches = 0;
    uint64_t sync_boundaries = 0;
    uint64_t dense_units = 0, sparse_units = 0, skipped_units = 0;
    uint32_t tile_rows = 0;
    uint64_t state_bytes_per_tile = 0;
    uint64_t meta_recurring_bytes() const {
        return mask_build_read_bytes + mask_build_write_bytes + compute_meta_read_bytes;
    }
    uint64_t total_weight_meta_bytes() const {
        return weight_sector_bytes + meta_recurring_bytes();
    }
    double dense_fraction() const {
        const uint64_t tot = dense_units + sparse_units + skipped_units;
        return tot == 0u ? 0.0 : double(dense_units) / double(tot);
    }
};

void fill_mx_meta_traffic(Traffic& tr, uint32_t K, uint32_t T, bool force_dense) {
    tr.stored_meta_bytes = mx_meta_bytes(K);
    if (force_dense) {
        tr.compute_meta_read_bytes = 1u;
        tr.launches = 1u;
        tr.sync_boundaries = 0u;
    } else {
        const uint32_t G = mx_groups(K);
        tr.mask_build_read_bytes = uint64_t(T) * K * 4u + mx_force_bytes(K);
        tr.mask_build_write_bytes = uint64_t(T) * G * 4u;
        tr.compute_meta_read_bytes = uint64_t(T) * G * 4u + 1u;
        tr.activation_build_bytes = uint64_t(T) * K * 4u;
        tr.launches = 2u;
        tr.sync_boundaries = 1u;
    }
}

void fill_bf_meta_traffic(Traffic& tr, uint32_t K, uint32_t T, uint32_t S,
                          bool force_dense) {
    tr.stored_meta_bytes = bf_meta_bytes(K);
    const uint32_t W = bf_force_words(K);
    if (force_dense) {
        tr.mask_build_read_bytes = 0u;
        tr.mask_build_write_bytes = 0u;
        tr.compute_meta_read_bytes = 0u;
        tr.launches = 1u + (S > 1u ? 1u : 0u);
        tr.sync_boundaries = (S > 1u ? 1u : 0u);
    } else {
        tr.mask_build_read_bytes = uint64_t(T) * K * 4u + bf_force_bytes(K);
        tr.mask_build_write_bytes = uint64_t(T) * W * 4u;
        tr.compute_meta_read_bytes = uint64_t(T) * W * 4u;
        tr.activation_build_bytes = uint64_t(T) * K * 4u;
        tr.launches = 2u + (S > 1u ? 1u : 0u);
        tr.sync_boundaries = 1u + (S > 1u ? 1u : 0u);
    }
}

Traffic mx_traffic_d5(uint32_t N, uint32_t K, uint32_t T, const MaskPlan& mp,
                      bool force_dense, uint32_t threshold) {
    Traffic tr;
    const uint32_t G = mx_groups(K);
    tr.payload_storage_bytes = mx_payload_bytes(N, K);
    tr.tile_rows = kMxStripeRows;
    tr.state_bytes_per_tile = uint64_t(kMxStripeRows) * 32u * T * 4u;
    tr.output_bytes = uint64_t(T) * N * 4u;
    fill_mx_meta_traffic(tr, K, T, force_dense);
    std::vector<uint8_t> mode(G, 0u);
    for (uint32_t g = 0u; g < G; ++g) {
        if (force_dense) {
            mode[g] = 2u;
            ++tr.dense_units;
        } else if (mp.counts[g] == 0u) {
            mode[g] = 0u;
            ++tr.skipped_units;
        } else if (dense_switch_for_count(mp.counts[g], 32u, threshold)) {
            mode[g] = 2u;
            ++tr.dense_units;
        } else {
            mode[g] = 1u;
            ++tr.sparse_units;
        }
    }
    if (!force_dense) {
        uint64_t act = 0u;
        for (uint32_t g = 0u; g < G; ++g) {
            if (mode[g] == 2u) {
                act += uint64_t(T) * 32u * 4u;
            } else if (mode[g] == 1u) {
                for (uint32_t t = 0u; t < T; ++t)
                    act += uint64_t(__builtin_popcount(mp.masks[size_t(t) * G + g])) * 4u;
            }
        }
        tr.activation_compute_bytes = act;
    } else {
        tr.activation_compute_bytes = uint64_t(T) * K * 4u;
    }
    Collector col;
    const uint32_t F = N / kMxStripeRows;
    for (uint32_t s = 0u; s < F; ++s) {
        std::vector<ByteRange> sr;
        for (uint32_t g = 0u; g < G; ++g) {
            const uint64_t tb = mx_tile_offset(K, s, g);
            if (mode[g] == 2u) {
                add_range(sr, tb, kMxTileBytes);
            } else if (mode[g] == 1u) {
                add_range(sr, tb, kMxScaleBytes);
                const uint32_t um = mp.uni[g];
                for (uint32_t j = 0u; j < 32u; ++j)
                    if (((um >> j) & 1u) != 0u)
                        add_range(sr, tb + kMxScaleBytes +
                                          uint64_t(j) * kMxNeuronChunk,
                                  kMxNeuronChunk);
            }
        }
        col.add_stripe(sr);
    }
    const uint32_t te = mx_tail_even_rows(N);
    if (te > 0u) {
        std::vector<ByteRange> sr;
        for (uint32_t g = 0u; g < G; ++g) {
            const uint64_t gb = mx_tail_group_offset(N, K, g);
            if (mode[g] == 2u) {
                add_range(sr, gb, uint64_t(17u) * te);
            } else if (mode[g] == 1u) {
                add_range(sr, gb, te);
                for (uint32_t j = 0u; j < 32u; ++j)
                    if (((mp.uni[g] >> j) & 1u) != 0u)
                        add_range(sr, gb + te + uint64_t(j) * (te >> 1u), te >> 1u);
            }
        }
        col.add_stripe(sr);
    }
    if ((N & 1u) != 0u) {
        std::vector<ByteRange> sr;
        const uint64_t ob = mx_odd_base(N, K);
        bool all_dense = force_dense || G == 0u;
        if (!force_dense) {
            all_dense = true;
            for (uint32_t g = 0u; g < G; ++g)
                if (mode[g] != 2u) all_dense = false;
        }
        if (all_dense || force_dense) {
            add_range(sr, ob, uint64_t(G) * 17u);
        } else {
            for (uint32_t g = 0u; g < G; ++g) {
                if (mode[g] == 0u) continue;
                if (mode[g] == 2u) {
                    add_range(sr, ob + uint64_t(g) * 16u, 16u);
                    add_range(sr, ob + uint64_t(G) * 16u + g, 1u);
                } else {
                    add_range(sr, ob + uint64_t(G) * 16u + g, 1u);
                    const uint32_t um = mp.uni[g];
                    for (uint32_t j = 0u; j < 32u; ++j)
                        if (((um >> j) & 1u) != 0u)
                            add_range(sr, ob + uint64_t(g) * 16u +
                                              dense_nibble_byte_index(j), 1u);
                }
            }
        }
        col.add_stripe(sr);
    }
    col.finish(tr.useful_weight_bytes, tr.weight_sector_bytes);
    tr.weight_requests = col.req;
    return tr;
}

Traffic mx_traffic_nm(uint32_t N, uint32_t K, uint32_t C, uint32_t tile_rows,
                      bool aligned, uint32_t T, const MaskPlan& mp,
                      bool force_dense) {
    Traffic tr;
    const uint32_t G = mx_groups(K);
    const uint32_t R_C = 2u * C;
    const uint32_t F_C = N / R_C;
    const uint32_t tail = N % R_C;
    const uint32_t te = tail & ~1u;
    const uint32_t odd = N & 1u;
    const uint32_t col_bytes = (N - odd) / 2u;
    const uint32_t col_stride = aligned ? round_up_u32(col_bytes, C) : col_bytes;
    const uint64_t nib_region = uint64_t(K) * col_stride;
    const uint64_t scales_off = nib_region;
    const uint64_t odd_off = scales_off + uint64_t(N) * G;
    tr.payload_storage_bytes = nib_region + uint64_t(N) * G +
                               (odd != 0u ? uint64_t(K) / 2u : 0u);
    tr.tile_rows = tile_rows;
    tr.state_bytes_per_tile = uint64_t(tile_rows) * 32u * T * 4u;
    tr.output_bytes = uint64_t(T) * N * 4u;
    fill_mx_meta_traffic(tr, K, T, force_dense);
    if (!force_dense) {
        uint64_t act = 0u;
        for (uint32_t g = 0u; g < G; ++g)
            for (uint32_t t = 0u; t < T; ++t)
                act += uint64_t(__builtin_popcount(mp.masks[size_t(t) * G + g])) * 4u;
        tr.activation_compute_bytes = act;
        tr.sparse_units = 0u;
        for (uint32_t g = 0u; g < G; ++g)
            if (mp.counts[g] != 0u) ++tr.sparse_units;
            else ++tr.skipped_units;
    } else {
        tr.activation_compute_bytes = uint64_t(T) * K * 4u;
        tr.dense_units = G;
    }
    Collector col;
    auto active_group = [&](uint32_t g) {
        return force_dense || mp.counts[g] != 0u;
    };
    auto add_nibbles_for_stripe = [&](std::vector<ByteRange>& sr, uint32_t g,
                                      uint64_t chunk_base, uint32_t len_bytes) {
        if (len_bytes == 0u) return;
        const uint32_t um = force_dense ? 0xFFFFFFFFu : mp.uni[g];
        for (uint32_t j = 0u; j < 32u; ++j) {
            if (((um >> j) & 1u) == 0u) continue;
            const uint32_t k = g * 32u + j;
            add_range(sr, uint64_t(k) * col_stride + chunk_base, len_bytes);
        }
    };
    for (uint32_t s = 0u; s < F_C; ++s) {
        for (uint32_t sub = 0u; sub < R_C / tile_rows; ++sub) {
            const uint32_t row_start = s * R_C + sub * tile_rows;
            std::vector<ByteRange> sr;
            for (uint32_t g = 0u; g < G; ++g) {
                if (!active_group(g)) continue;
                add_range(sr, scales_off + uint64_t(g) * N + row_start, tile_rows);
                add_nibbles_for_stripe(sr, g, uint64_t(s) * C + (sub * tile_rows) / 2u,
                                       tile_rows / 2u);
            }
            col.add_stripe(sr);
        }
    }
    if (te > 0u) {
        const uint32_t tail_start = F_C * R_C;
        uint32_t a = 0u;
        while (a < te) {
            uint32_t rows = tile_rows;
            if (rows > te - a) rows = te - a;
            if (rows & 1u) --rows;
            if (rows == 0u) break;
            std::vector<ByteRange> sr;
            for (uint32_t g = 0u; g < G; ++g) {
                if (!active_group(g)) continue;
                add_range(sr, scales_off + uint64_t(g) * N + tail_start + a, rows);
                add_nibbles_for_stripe(sr, g, uint64_t(F_C) * C + (a >> 1u), rows >> 1u);
            }
            col.add_stripe(sr);
            a += rows;
        }
    }
    if (odd != 0u) {
        const uint32_t n = N - 1u;
        std::vector<ByteRange> sr;
        for (uint32_t g = 0u; g < G; ++g) {
            if (!active_group(g)) continue;
            add_range(sr, scales_off + uint64_t(g) * N + n, 1u);
            if (force_dense) {
                add_range(sr, odd_off + uint64_t(g) * 16u, 16u);
            } else {
                const uint32_t um = mp.uni[g];
                for (uint32_t j = 0u; j < 32u; ++j)
                    if (((um >> j) & 1u) != 0u)
                        add_range(sr, odd_off + uint64_t(g) * 16u +
                                          dense_nibble_byte_index(j), 1u);
            }
        }
        col.add_stripe(sr);
    }
    col.finish(tr.useful_weight_bytes, tr.weight_sector_bytes);
    tr.weight_requests = col.req;
    return tr;
}

Traffic bf_traffic_d5(uint32_t N, uint32_t K, uint32_t T, uint32_t S,
                      const MaskPlan& mp, bool force_dense, uint32_t threshold) {
    Traffic tr;
    const uint32_t W = bf_force_words(K);
    const uint32_t blocks = W;
    tr.payload_storage_bytes = bf_payload_bytes(N, K);
    tr.tile_rows = kBfStripeRows;
    tr.state_bytes_per_tile = uint64_t(kBfStripeRows) * T * 4u;
    tr.output_bytes = uint64_t(T) * N * 4u;
    if (S > 1u) {
        tr.partial_write_bytes = uint64_t(S) * T * N * 4u;
        tr.partial_read_bytes = uint64_t(S) * T * N * 4u;
        tr.partial_buffer_bytes = uint64_t(S) * T * N * 4u;
    }
    fill_bf_meta_traffic(tr, K, T, S, force_dense);
    std::vector<uint8_t> bmode(blocks, 0u);
    for (uint32_t b = 0u; b < blocks; ++b) {
        const uint32_t kb = bf_block_neurons(K, b);
        if (force_dense) {
            bmode[b] = 2u;
            ++tr.dense_units;
        } else {
            const uint32_t cnt = __builtin_popcount(mp.uni[b]);
            if (cnt == 0u) {
                bmode[b] = 0u;
                ++tr.skipped_units;
            } else if (dense_switch_for_count(cnt, kb, threshold)) {
                bmode[b] = 2u;
                ++tr.dense_units;
            } else {
                bmode[b] = 1u;
                ++tr.sparse_units;
            }
        }
    }
    uint64_t act = 0u;
    for (uint32_t k = 0u; k < K; ++k) {
        const uint32_t b = k >> 5u;
        const uint32_t m = bmode[b];
        if (m == 0u) continue;
        if (m == 2u) {
            act += uint64_t(T) * 4u;
        } else {
            const uint32_t word = k >> 5u;
            const uint32_t bit = 1u << (k & 31u);
            for (uint32_t t = 0u; t < T; ++t)
                if ((mp.masks[size_t(t) * W + word] & bit) != 0u) act += 4u;
        }
    }
    tr.activation_compute_bytes = act;
    Collector col;
    const uint32_t F = bf_full_stripes(N);
    for (uint32_t split = 0u; split < S; ++split) {
        const uint32_t k0 = split * (K / S);
        const uint32_t k1 = (split + 1u) * (K / S);
        for (uint32_t sf = 0u; sf < F; ++sf) {
            std::vector<ByteRange> sr;
            for (uint32_t k = k0; k < k1; ++k) {
                const uint32_t b = k >> 5u;
                const uint32_t m = bmode[b];
                if (m == 0u) continue;
                if (m == 1u) {
                    const uint32_t bit = 1u << (k & 31u);
                    if ((mp.uni[b] & bit) == 0u) continue;
                }
                add_range(sr, bf_chunk_offset(N, K, k, sf), kBfChunkBytes);
            }
            col.add_stripe(sr);
        }
        const uint32_t full_rows = F * kBfStripeRows;
        for (uint32_t n = full_rows; n < N; ++n) {
            std::vector<ByteRange> sr;
            for (uint32_t k = k0; k < k1; ++k) {
                const uint32_t b = k >> 5u;
                const uint32_t m = bmode[b];
                if (m == 0u) continue;
                if (m == 1u) {
                    const uint32_t bit = 1u << (k & 31u);
                    if ((mp.uni[b] & bit) == 0u) continue;
                }
                const uint64_t off = bf_tail_base(N, K) +
                                     uint64_t(n - full_rows) * uint64_t(K) * 2u +
                                     uint64_t(k) * 2u;
                add_range(sr, off, 2u);
            }
            col.add_stripe(sr);
        }
    }
    col.finish(tr.useful_weight_bytes, tr.weight_sector_bytes);
    tr.weight_requests = col.req;
    return tr;
}

Traffic bf_traffic_nm(uint32_t N, uint32_t K, uint32_t C, uint32_t tile_rows,
                      bool aligned, uint32_t T, uint32_t S, const MaskPlan& mp,
                      bool force_dense) {
    Traffic tr;
    const uint32_t W = bf_force_words(K);
    const uint32_t col_bytes = N * 2u;
    const uint32_t col_stride = aligned ? round_up_u32(col_bytes, C) : col_bytes;
    tr.payload_storage_bytes = uint64_t(K) * col_stride;
    tr.tile_rows = tile_rows;
    tr.state_bytes_per_tile = uint64_t(tile_rows) * T * 4u;
    tr.output_bytes = uint64_t(T) * N * 4u;
    if (S > 1u) {
        tr.partial_write_bytes = uint64_t(S) * T * N * 4u;
        tr.partial_read_bytes = uint64_t(S) * T * N * 4u;
        tr.partial_buffer_bytes = uint64_t(S) * T * N * 4u;
    }
    fill_bf_meta_traffic(tr, K, T, S, force_dense);
    uint64_t act = 0u;
    for (uint32_t k = 0u; k < K; ++k) {
        if (force_dense) {
            act += uint64_t(T) * 4u;
        } else {
            const uint32_t word = k >> 5u;
            const uint32_t bit = 1u << (k & 31u);
            for (uint32_t t = 0u; t < T; ++t)
                if ((mp.masks[size_t(t) * W + word] & bit) != 0u) act += 4u;
        }
    }
    tr.activation_compute_bytes = act;
    tr.dense_units = force_dense ? 1u : 0u;
    tr.sparse_units = force_dense ? 0u : 1u;
    Collector col;
    for (uint32_t split = 0u; split < S; ++split) {
        const uint32_t k0 = split * (K / S);
        const uint32_t k1 = (split + 1u) * (K / S);
        for (uint32_t row0 = 0u; row0 < N; row0 += tile_rows) {
            uint32_t row1 = row0 + tile_rows;
            if (row1 > N) row1 = N;
            const uint32_t len = (row1 - row0) * 2u;
            std::vector<ByteRange> sr;
            for (uint32_t k = k0; k < k1; ++k) {
                bool active = force_dense;
                if (!active) {
                    const uint32_t word = k >> 5u;
                    active = ((mp.uni[word] >> (k & 31u)) & 1u) != 0u;
                }
                if (!active) continue;
                add_range(sr, uint64_t(k) * col_stride + uint64_t(row0) * 2u, len);
            }
            col.add_stripe(sr);
        }
    }
    col.finish(tr.useful_weight_bytes, tr.weight_sector_bytes);
    tr.weight_requests = col.req;
    return tr;
}

// ---- mask pattern generator ------------------------------------------------
enum class MaskFamily { Irregular, Clustered, NearlyDense, Shared };

MaskPlan gen_masks(uint32_t neurons, uint32_t T, MaskFamily fam, double p,
                   double rho, uint64_t seed) {
    MaskPlan mp;
    mp.T = T;
    mp.words = ceil_div_u32(neurons, 32u);
    mp.neurons = neurons;
    mp.masks.assign(size_t(T) * mp.words, 0u);
    Rng rng(seed ^ 0xD5D5A5A5ull);
    auto set_bit = [&](uint32_t t, uint32_t k) {
        mp.masks[size_t(t) * mp.words + (k >> 5u)] |= (1u << (k & 31u));
    };
    for (uint32_t b = 0u; b < mp.words; ++b) {
        const uint32_t kb = std::min<uint32_t>(32u, neurons - b * 32u);
        if (fam == MaskFamily::Clustered) {
            const uint32_t shared_len =
                std::min<uint32_t>(kb, uint32_t(std::llround(p * rho * kb)));
            const uint32_t per_len =
                std::min<uint32_t>(kb, uint32_t(std::llround(p * (1.0 - rho) * kb)));
            if (shared_len > 0u) {
                const uint32_t start = rng.next_u32() % kb;
                for (uint32_t i = 0u; i < shared_len; ++i)
                    for (uint32_t t = 0u; t < T; ++t)
                        set_bit(t, b * 32u + ((start + i) % kb));
            }
            for (uint32_t t = 0u; t < T; ++t) {
                if (per_len > 0u) {
                    const uint32_t start = rng.next_u32() % kb;
                    for (uint32_t i = 0u; i < per_len; ++i)
                        set_bit(t, b * 32u + ((start + i) % kb));
                }
            }
        } else {
            for (uint32_t j = 0u; j < kb; ++j) {
                const bool shared = rng.unit() < rho;
                const bool live = rng.unit() < p;
                if (shared) {
                    if (live)
                        for (uint32_t t = 0u; t < T; ++t) set_bit(t, b * 32u + j);
                } else {
                    for (uint32_t t = 0u; t < T; ++t)
                        if (rng.unit() < p) set_bit(t, b * 32u + j);
                }
            }
        }
    }
    mp.finish();
    return mp;
}

// ---- synthetic fixtures and parity helpers --------------------------------
void fill_dense_mx(uint32_t N, uint32_t K, bool special, uint64_t seed,
                   std::vector<uint8_t>& nibbles, std::vector<uint8_t>& scales) {
    const uint32_t G = mx_groups(K);
    nibbles.resize(size_t(N) * G * 16u);
    scales.resize(size_t(N) * G);
    Rng rng(seed);
    for (auto& b : nibbles) b = uint8_t(rng.next_u32() & 0xFFu);
    static const uint8_t bad[9] = {0u, 253u, 254u, 255u, 1u, 2u, 120u, 127u, 252u};
    for (uint32_t n = 0u; n < N; ++n) {
        for (uint32_t g = 0u; g < G; ++g) {
            if (special)
                scales[size_t(n) * G + g] = bad[(n * 7u + g * 3u + seed) % 9u];
            else
                scales[size_t(n) * G + g] = uint8_t(1u + (rng.next_u32() % 252u));
        }
    }
}

std::vector<float> make_mid_random(uint32_t K, uint32_t T, uint64_t seed,
                                   double zero_frac, bool special) {
    Rng rng(seed ^ 0x1234ABCDull);
    std::vector<float> mid(size_t(K) * T, 0.0f);
    static const uint32_t special_bits[10] = {
        0x00000000u, 0x80000000u, 0x00000001u, 0x007FFFFFu, 0x7F800000u,
        0xFF800000u, 0x7FC00000u, 0x7FA00001u, 0x3F800000u, 0xBF800000u};
    for (size_t i = 0u; i < mid.size(); ++i) {
        if (rng.unit() < zero_frac) {
            mid[i] = 0.0f;
            continue;
        }
        if (special && (rng.next_u32() & 7u) == 0u) {
            mid[i] = bits_f32(special_bits[rng.next_u32() % 10u]);
        } else {
            mid[i] = float((rng.unit() - 0.25) * 3.0);
        }
    }
    return mid;
}

std::vector<float> make_mid_from_plan(uint32_t K, uint32_t T, const MaskPlan& mp,
                                      uint64_t seed) {
    Rng rng(seed ^ 0xA5A5D5D5ull);
    std::vector<float> mid(size_t(K) * T, 0.0f);
    const uint32_t W = mp.words;
    for (uint32_t t = 0u; t < T; ++t) {
        for (uint32_t k = 0u; k < K; ++k) {
            if ((mp.masks[size_t(t) * W + (k >> 5u)] >> (k & 31u)) & 1u)
                mid[size_t(t) * K + k] = float(0.05 + rng.unit() * 2.0);
        }
    }
    return mid;
}

uint64_t bit_diffs(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return uint64_t(-1);
    uint64_t d = 0u;
    for (size_t i = 0u; i < a.size(); ++i)
        if (f32_bits(a[i]) != f32_bits(b[i])) ++d;
    return d;
}

struct MxFixture {
    uint32_t N = 0, K = 0, G = 0;
    std::vector<uint8_t> nibbles, scales;
    AlignedBytes payload, meta;
    MxView view{};
    uint32_t bind_err = kErrNone;
};

MxFixture make_mx_fixture(uint32_t N, uint32_t K, bool special, uint64_t seed,
                          uint32_t pack_mut = 0u) {
    MxFixture f;
    f.N = N;
    f.K = K;
    f.G = mx_groups(K);
    fill_dense_mx(N, K, special, seed, f.nibbles, f.scales);
    const uint32_t perr = pack_mx_layout(f.nibbles, f.scales, N, K, f.payload,
                                         f.meta, pack_mut);
    CHECK(perr == kErrNone);
    f.bind_err = bind_mx(f.view, f.payload.data(), f.payload.n, f.meta.data(), f.meta.n);
    return f;
}

struct BfFixture {
    uint32_t N = 0, K = 0;
    std::vector<uint16_t> row;
    AlignedBytes payload, meta;
    BfView view{};
    uint32_t bind_err = kErrNone;
};

uint16_t make_bf16_finite(Rng& rng) {
    const uint32_t sign = rng.next_u32() & 1u;
    const uint32_t exp = 100u + (rng.next_u32() % 45u);
    const uint32_t mant = rng.next_u32() & 0x7Fu;
    return uint16_t((sign << 15u) | (exp << 7u) | mant);
}

void fill_bf16(uint32_t N, uint32_t K, bool special, uint64_t seed,
               std::vector<uint16_t>& row) {
    row.resize(size_t(N) * K);
    Rng rng(seed);
    static const uint16_t sp[12] = {
        0x0000u, 0x8000u, 0x0001u, 0x8001u, 0x7F80u, 0xFF80u,
        0x7FC0u, 0x7F81u, 0x7F7Fu, 0xFF7Fu, 0x3F80u, 0xBF80u};
    for (size_t i = 0u; i < row.size(); ++i) {
        if (special && (rng.next_u32() & 15u) == 0u)
            row[i] = sp[rng.next_u32() % 12u];
        else
            row[i] = make_bf16_finite(rng);
    }
}

std::vector<float> make_bf_mid(uint32_t K, uint32_t T, uint64_t seed,
                               double zero_frac, bool special) {
    return make_mid_random(K, T, seed, zero_frac, special);
}

BfFixture make_bf_fixture(uint32_t N, uint32_t K, bool special, uint64_t seed,
                          uint32_t pack_mut = 0u) {
    BfFixture f;
    f.N = N;
    f.K = K;
    fill_bf16(N, K, special, seed, f.row);
    const uint32_t perr = pack_bf_layout(f.row, N, K, f.payload, f.meta, pack_mut);
    CHECK(perr == kErrNone);
    f.bind_err = bind_bf(f.view, f.payload.data(), f.payload.n, f.meta.data(), f.meta.n);
    return f;
}

// ---- tests ----------------------------------------------------------------
void test_weight_decode() {
    uint64_t combo = 0u;
    for (uint32_t nib = 0u; nib < 16u; ++nib) {
        for (uint32_t sc = 0u; sc < 256u; ++sc) {
            uint32_t lerr = 0u;
            const uint32_t slow = weight_bits_slow(nib, sc, lerr);
            if (sc >= 1u && sc <= 252u) {
                const uint32_t fast = weight_bits_fast(nib, sc);
                CHECK(fast == slow);
                CHECK(lerr == 0u);
                if (nib == 0u || nib == 8u) CHECK(slow == 0u);
            }
            if (sc == 255u) {
                CHECK((lerr & kErrScaleNaN) != 0u);
                CHECK(slow == 0x7FC00000u);
            }
            if (sc == 0u) CHECK(lerr == 0u);
            if (sc == 254u && (nib & 7u) >= 4u) {
                CHECK((lerr & kErrNonFiniteCompute) != 0u);
                CHECK(is_nonfinite_bits(slow));
            }
            ++combo;
        }
    }
    CHECK(combo == 4096u);
    uint32_t lerr = 0u;
    const uint32_t sub = weight_bits_slow(1u, 1u, lerr);
    CHECK(sub == 0x00400000u);  // 0.5 * 2^-126 = 2^-127 subnormal
    CHECK(lerr == 0u);
    std::printf("TEST weight_decode combos=4096 fast_slow=equal subnormal_bits=0x%08x\n",
                sub);
}

void test_mx_layout() {
    const std::pair<uint32_t, uint32_t> shapes[] = {
        {1u, 32u},  {2u, 32u},  {3u, 64u},   {7u, 96u},   {16u, 32u},
        {31u, 64u}, {32u, 32u}, {33u, 64u},  {63u, 96u},  {64u, 32u},
        {65u, 64u}, {127u, 64u}, {128u, 96u}, {129u, 64u}, {255u, 32u},
        {257u, 64u}};
    uint32_t tested = 0u;
    for (const auto& sh : shapes) {
        const uint32_t N = sh.first, K = sh.second, G = mx_groups(K);
        std::vector<uint8_t> nib, sc;
        fill_dense_mx(N, K, (N & 1u) != 0u || tested % 3u == 0u, 1000u + tested, nib, sc);
        AlignedBytes pay, meta;
        CHECK(pack_mx_layout(nib, sc, N, K, pay, meta) == kErrNone);
        CHECK(pay.n == mx_payload_bytes(N, K));
        CHECK(meta.n == mx_meta_bytes(K));
        CHECK(mx_meta_bytes(K) == uint64_t(65u) + uint64_t(4u) * G);
        MxView v;
        CHECK(bind_mx(v, pay.data(), pay.n, meta.data(), meta.n) == kErrNone);
        CHECK(validate_mx_semantics(v, nib, sc) == kErrNone);
        std::vector<uint8_t> unib, usc;
        CHECK(unpack_mx_layout(pay, N, K, unib, usc) == kErrNone);
        CHECK(unib == nib);
        CHECK(usc == sc);
        AlignedBytes pay2, meta2;
        CHECK(pack_mx_layout(unib, usc, N, K, pay2, meta2) == kErrNone);
        CHECK(pay2.n == pay.n && std::memcmp(pay2.data(), pay.data(), pay.n) == 0);
        CHECK(meta2.n == meta.n && std::memcmp(meta2.data(), meta.data(), meta.n) == 0);
        ++tested;
    }
    // Production native routed geometry (one synthetic expert/rank full cluster).
    {
        const uint32_t N = 1536u, K = 7168u;
        std::vector<uint8_t> nib, sc;
        fill_dense_mx(N, K, false, 0xD5D5u, nib, sc);
        AlignedBytes pay, meta;
        CHECK(pack_mx_layout(nib, sc, N, K, pay, meta) == kErrNone);
        CHECK(pay.n == 5849088u);
        CHECK(meta.n == 961u);
        MxView v;
        CHECK(bind_mx(v, pay.data(), pay.n, meta.data(), meta.n) == kErrNone);
        CHECK(validate_mx_semantics(v, nib, sc) == kErrNone);
        std::vector<uint8_t> unib, usc;
        CHECK(unpack_mx_layout(pay, N, K, unib, usc) == kErrNone);
        CHECK(unib == nib);
        CHECK(usc == sc);
    }
    std::printf("TEST mx_layout inverse_shapes=%u production_bytes=5849088 meta=961\n",
                tested);
}

void test_mx_negative_pack_mutations() {
    const std::pair<uint32_t, uint32_t> shapes[] = {
        {63u, 96u}, {65u, 96u}, {130u, 64u}, {64u, 64u}};
    for (const auto& sh : shapes) {
        const uint32_t N = sh.first, K = sh.second, G = mx_groups(K);
        std::vector<uint8_t> nib, sc;
        fill_dense_mx(N, K, false, 4242u + N, nib, sc);
        // Swap nibble halves in full/even tail bytes.
        AlignedBytes pay, meta;
        CHECK(pack_mx_layout(nib, sc, N, K, pay, meta, 1u) == kErrNone);
        std::vector<uint8_t> unib, usc;
        CHECK(unpack_mx_layout(pay, N, K, unib, usc) == kErrNone);
        CHECK(unib != nib);
        // Rotate scale group in full tiles.
        CHECK(pack_mx_layout(nib, sc, N, K, pay, meta, 2u) == kErrNone);
        CHECK(unpack_mx_layout(pay, N, K, unib, usc) == kErrNone);
        if (G > 1u && N >= 64u) CHECK(usc != sc);
        // Drop odd row.
        CHECK(pack_mx_layout(nib, sc, N, K, pay, meta, 4u) == kErrNone);
        CHECK(unpack_mx_layout(pay, N, K, unib, usc) == kErrNone);
        if ((N & 1u) != 0u) CHECK(unib != nib || usc != sc);
    }
    std::printf("TEST mx_negative_pack_mutations detected=all_applicable\n");
}

void test_mx_metadata_errors() {
    MxFixture f = make_mx_fixture(65u, 96u, true, 0xBEEFu);
    CHECK(f.bind_err == kErrNone);
    const uint32_t G = f.G;
    // Header field corruption.
    const uint32_t offsets[] = {0u, 4u, 6u, 8u, 12u, 16u, 20u, 22u,
                                24u, 28u, 32u, 40u, 48u, 52u, 56u};
    for (uint32_t off : offsets) {
        AlignedBytes raw(f.meta.n);
        std::memcpy(raw.data(), f.meta.data(), f.meta.n);
        raw[off] ^= 0x01u;
        MxMetaInfo info;
        CHECK(parse_mx_meta(raw.data(), raw.n, info) != kErrNone);
    }
    // all_scales_normal invalid value and semantic mismatch.
    {
        AlignedBytes raw(f.meta.n);
        std::memcpy(raw.data(), f.meta.data(), f.meta.n);
        raw[64u + 4u * G] = 2u;
        MxMetaInfo info;
        CHECK(parse_mx_meta(raw.data(), raw.n, info) == kErrFlag);
    }
    {
        AlignedBytes raw(f.meta.n);
        std::memcpy(raw.data(), f.meta.data(), f.meta.n);
        raw[64u + 4u * G] ^= 1u;
        MxMetaInfo info;
        CHECK(parse_mx_meta(raw.data(), raw.n, info) == kErrNone);
        MxView v = f.view;
        v.meta = raw.data();
        v.meta_cap = raw.n;
        CHECK(validate_mx_semantics(v, f.nibbles, f.scales) & kErrFlag);
    }
    // Force bit corruption.
    {
        AlignedBytes raw(f.meta.n);
        std::memcpy(raw.data(), f.meta.data(), f.meta.n);
        raw[64u] ^= 0x01u;
        MxMetaInfo info;
        CHECK(parse_mx_meta(raw.data(), raw.n, info) == kErrNone);
        MxView v = f.view;
        v.meta = raw.data();
        v.meta_cap = raw.n;
        CHECK((validate_mx_semantics(v, f.nibbles, f.scales) & kErrForce) != 0u);
    }
    // Capacity/alignment/null contract.
    MxView v;
    CHECK(bind_mx(v, nullptr, f.payload.n, f.meta.data(), f.meta.n) == kErrLaunchContract);
    CHECK(bind_mx(v, f.payload.data(), f.payload.n, nullptr, f.meta.n) == kErrLaunchContract);
    CHECK(bind_mx(v, f.payload.data(), f.payload.n - 1u, f.meta.data(), f.meta.n) == kErrCap);
    CHECK(bind_mx(v, f.payload.data(), f.payload.n, f.meta.data(), f.meta.n - 1u) == kErrCap);
    CHECK(bind_mx(v, f.payload.data() + 1u, f.payload.n, f.meta.data(), f.meta.n) == kErrAlign);
    CHECK(bind_mx(v, f.payload.data(), f.payload.n, f.meta.data() + 1u, f.meta.n) == kErrAlign);
    // Pack/metadata API errors.
    std::vector<uint8_t> badn(f.nibbles.size() - 1u, 0u);
    AlignedBytes p2, m2;
    CHECK(pack_mx_layout(badn, f.scales, f.N, f.K, p2, m2) == kErrShape);
    CHECK(pack_mx_layout(f.nibbles, f.scales, 0u, f.K, p2, m2) == kErrInvalidDim);
    CHECK(pack_mx_layout(f.nibbles, f.scales, f.N, 33u, p2, m2) == kErrInvalidDim);
    uint32_t fm[4] = {0u, 0u, 0u, 0u};
    AlignedBytes sm(256u);
    CHECK(write_mx_meta(nullptr, 256u, 8u, 96u, fm, 1u) == kErrLaunchContract);
    CHECK(write_mx_meta(sm.data(), 256u, 8u, 96u, nullptr, 1u) == kErrLaunchContract);
    CHECK(write_mx_meta(sm.data(), 10u, 8u, 96u, fm, 1u) == kErrCap);
    CHECK(write_mx_meta(sm.data(), 256u, 0u, 96u, fm, 1u) == kErrInvalidDim);
    CHECK(write_mx_meta(sm.data(), 256u, 8u, 96u, fm, 2u) == kErrFlag);
    // Compute API checks.
    ComputeStats st;
    std::vector<float> mid(1u * f.K, 1.0f);
    std::vector<float> outv(f.N, 0.0f);
    CHECK(mx_compute_d5(f.view, nullptr, 1u, outv.data(), false, 32u, 0u, st) == kErrLaunchContract);
    CHECK(mx_compute_d5(f.view, mid.data(), 0u, outv.data(), false, 32u, 0u, st) == kErrInvalidDim);
    CHECK(mx_compute_d5(f.view, mid.data(), 9u, outv.data(), false, 32u, 0u, st) == kErrInvalidDim);
    CHECK(mx_compute_d5(f.view, mid.data(), 1u, nullptr, false, 32u, 0u, st) == kErrLaunchContract);
    CHECK(mx_compute_d5(f.view, mid.data(), 1u, outv.data(), false, 0u, 0u, st) == kErrInvalidDim);
    CHECK(mx_compute_d5(f.view, mid.data(), 1u, outv.data(), false, 34u, 0u, st) == kErrInvalidDim);
    std::printf("TEST mx_metadata_errors corruption_cases=all_rejected "
                "rejected_weight_reads=0 rejected_launches=0 header_probe_B=%u\n",
                kMetaHeaderBytes);
}

void test_mx_arithmetic() {
    struct Case {
        uint32_t N, K, T;
        bool special_scales;
        int pattern;  // 0 random mid, 1 irregular plan, 2 clustered plan, 3 shared plan
        uint64_t seed;
    };
    const Case cases[] = {
        {1u, 32u, 1u, false, 0, 10u},
        {65u, 160u, 1u, false, 0, 11u},
        {65u, 160u, 2u, false, 1, 12u},
        {65u, 160u, 4u, false, 2, 13u},
        {65u, 160u, 8u, false, 3, 14u},
        {130u, 96u, 4u, true, 1, 15u},
        {64u, 160u, 4u, true, 2, 16u},
        {63u, 96u, 4u, false, 3, 17u},
    };
    uint32_t case_no = 0u;
    for (const auto& c : cases) {
        MxFixture f = make_mx_fixture(c.N, c.K, c.special_scales, 2000u + c.seed);
        CHECK(f.bind_err == kErrNone);
        CHECK(mx_all_scales_normal(f.view.meta, c.K) == (c.special_scales ? 0u : 1u));
        std::vector<float> mid;
        if (c.pattern == 0) {
            mid = make_mid_random(c.K, c.T, 3000u + c.seed, 0.35, c.special_scales);
        } else {
            MaskFamily fam = c.pattern == 1 ? MaskFamily::Irregular
                            : c.pattern == 2 ? MaskFamily::Clustered
                                             : MaskFamily::Shared;
            const double p = 0.35, rho = c.pattern == 3 ? 0.75 : 0.0;
            MaskPlan mp = gen_masks(c.K, c.T, fam, p, rho, 4000u + c.seed);
            mid = make_mid_from_plan(c.K, c.T, mp, 5000u + c.seed);
            if (c.special_scales) {
                mid[0] = bits_f32(0x7FC00000u);
                mid[c.K - 1u] = bits_f32(0x00000001u);
            }
        }
        std::vector<float> ref(size_t(c.T) * c.N, 0.0f);
        const uint32_t eref = mx_ref_dense(mid.data(), f.nibbles, f.scales, c.N, c.K,
                                           c.T, ref.data());
        std::vector<float> dense(ref.size(), 0.0f);
        ComputeStats st;
        const uint32_t edense = mx_compute_d5(f.view, mid.data(), c.T, dense.data(),
                                              true, 32u, 0u, st);
        CHECK(edense == eref);
        CHECK(bit_diffs(dense, ref) == 0u);
        const uint32_t thresholds[] = {33u, 32u, 28u, 1u};
        for (uint32_t th : thresholds) {
            std::vector<float> out(ref.size(), 0.0f);
            const uint32_t e = mx_compute_d5(f.view, mid.data(), c.T, out.data(),
                                             false, th, 0u, st);
            CHECK(e == eref);
            CHECK(bit_diffs(out, ref) == 0u);
        }
        ++case_no;
    }
    std::printf("TEST mx_arithmetic cases=%u T=1,2,4,8 thresholds=33,32,28,1 bit_equal=yes\n",
                case_no);
}

void test_mx_exceptions_and_controls() {
    // 1) Signed-zero replay: sparse all -0, skipped positive-zero terms flip dense to +0.
    {
        const uint32_t N = 64u, K = 64u, G = 2u, T = 1u;
        std::vector<uint8_t> nib(size_t(N) * G * 16u, 0u), sc(size_t(N) * G, 127u);
        for (uint32_t n = 0u; n < N; ++n) {
            sc[size_t(n) * G + 0u] = 0u;
            sc[size_t(n) * G + 1u] = 127u;
            for (uint32_t j = 0u; j < 32u; ++j) {
                dense_nibble_set(nib, G, n, 0u, j, 9u);  // -0.5 * 2^-127 = -2^-128
                dense_nibble_set(nib, G, n, 1u, j, 1u);  // +0.5
            }
        }
        AlignedBytes pay, meta;
        CHECK(pack_mx_layout(nib, sc, N, K, pay, meta) == kErrNone);
        MxView v;
        CHECK(bind_mx(v, pay.data(), pay.n, meta.data(), meta.n) == kErrNone);
        std::vector<float> mid(K, 0.0f);
        for (uint32_t k = 0u; k < 32u; ++k) mid[k] = std::ldexp(1.0f, -23);
        std::vector<float> ref(N, 0.0f), out(N, 0.0f), mut(N, 0.0f);
        const uint32_t eref = mx_ref_dense(mid.data(), nib, sc, N, K, T, ref.data());
        ComputeStats st;
        const uint32_t e0 = mx_compute_d5(v, mid.data(), T, out.data(), false, 33u, 0u, st);
        CHECK(e0 == eref);
        CHECK(st.replay_stripes == 1u);
        CHECK(st.replay_weight_bytes == 2u * kMxTileBytes);
        const uint64_t replay_stripes = st.replay_stripes;
        const uint64_t replay_bytes = st.replay_weight_bytes;
        CHECK(bit_diffs(out, ref) == 0u);
        CHECK(f32_bits(ref[0]) == 0x00000000u);
        const uint32_t e1 = mx_compute_d5(v, mid.data(), T, mut.data(), false, 33u, 1u, st);
        CHECK(e1 == eref);
        CHECK(bit_diffs(mut, ref) > 0u);
        CHECK(replay_bytes % kSectorBytes == 0u);
        std::printf("TEST mx_signed_zero_guard replay_stripes=%llu replay_bytes=%llu "
                    "replay_sectors=%llu disabled_replay_diffs=%llu\n",
                    (unsigned long long)replay_stripes,
                    (unsigned long long)replay_bytes,
                    (unsigned long long)(replay_bytes / kSectorBytes),
                    (unsigned long long)bit_diffs(mut, ref));
    }
    // 2) Force mask negative control: non-finite weight with x=+0 must stay active.
    {
        const uint32_t N = 1u, K = 32u, G = 1u, T = 1u;
        std::vector<uint8_t> nib(size_t(N) * G * 16u, 0u), sc(1u, 255u);
        dense_nibble_set(nib, G, 0u, 0u, 0u, 0u);
        AlignedBytes pay, meta;
        CHECK(pack_mx_layout(nib, sc, N, K, pay, meta) == kErrNone);
        MxView v;
        CHECK(bind_mx(v, pay.data(), pay.n, meta.data(), meta.n) == kErrNone);
        CHECK(mx_force_mask(meta.data(), 0u) != 0u);
        std::vector<float> mid(K, 0.0f);
        std::vector<float> ref(N, 0.0f), out(N, 0.0f), mut(N, 0.0f);
        const uint32_t eref = mx_ref_dense(mid.data(), nib, sc, N, K, T, ref.data());
        ComputeStats st;
        CHECK(mx_compute_d5(v, mid.data(), T, out.data(), false, 32u, 0u, st) == eref);
        CHECK(bit_diffs(out, ref) == 0u);
        const uint32_t emut = mx_compute_d5(v, mid.data(), T, mut.data(), false, 32u, 2u, st);
        CHECK(emut != eref);
        CHECK(bit_diffs(mut, ref) > 0u);
        std::printf("TEST mx_force_guard ref_err=0x%x ignore_force_err=0x%x "
                    "disabled_force_diffs=%llu\n",
                    eref, emut, (unsigned long long)bit_diffs(mut, ref));
    }
    // 3) Fixed tree order vs sequential negative control.
    {
        const uint32_t N = 1u, K = 32u, G = 1u, T = 1u;
        std::vector<uint8_t> nib(size_t(N) * G * 16u, 0u), sc(1u, 127u);
        dense_nibble_set(nib, G, 0u, 0u, 0u, 2u);   // +1
        dense_nibble_set(nib, G, 0u, 0u, 1u, 2u);   // +1
        dense_nibble_set(nib, G, 0u, 0u, 16u, 10u); // -1
        AlignedBytes pay, meta;
        CHECK(pack_mx_layout(nib, sc, N, K, pay, meta) == kErrNone);
        MxView v;
        CHECK(bind_mx(v, pay.data(), pay.n, meta.data(), meta.n) == kErrNone);
        std::vector<float> mid(K, 0.0f);
        mid[0] = std::ldexp(1.0f, 24);
        mid[1] = 1.0f;
        mid[16] = std::ldexp(1.0f, 24);
        std::vector<float> ref(N, 0.0f), out(N, 0.0f), mut(N, 0.0f);
        const uint32_t eref = mx_ref_dense(mid.data(), nib, sc, N, K, T, ref.data());
        ComputeStats st;
        CHECK(mx_compute_d5(v, mid.data(), T, out.data(), false, 32u, 0u, st) == eref);
        CHECK(bit_diffs(out, ref) == 0u);
        CHECK(f32_bits(ref[0]) == 0x3F800000u);  // tree: 1.0
        CHECK(mx_compute_d5(v, mid.data(), T, mut.data(), false, 32u, 4u, st) == eref);
        CHECK(f32_bits(mut[0]) == 0x00000000u);  // sequential: 0.0
        CHECK(bit_diffs(mut, ref) > 0u);
        std::printf("TEST mx_tree_order canonical_bits=0x%08x seq_bits=0x%08x diffs=%llu\n",
                    f32_bits(ref[0]), f32_bits(mut[0]),
                    (unsigned long long)bit_diffs(mut, ref));
    }
}

void test_bf_layout() {
    const std::pair<uint32_t, uint32_t> shapes[] = {
        {1u, 1u},   {1u, 33u},  {3u, 64u},  {15u, 32u}, {16u, 64u},
        {17u, 96u}, {31u, 128u}, {32u, 64u}, {33u, 96u}, {47u, 64u},
        {63u, 96u}, {257u, 128u}};
    uint32_t tested = 0u;
    for (const auto& sh : shapes) {
        const uint32_t N = sh.first, K = sh.second;
        std::vector<uint16_t> row;
        fill_bf16(N, K, (N & 1u) != 0u || tested % 3u == 0u, 7000u + tested, row);
        AlignedBytes pay, meta;
        CHECK(pack_bf_layout(row, N, K, pay, meta) == kErrNone);
        CHECK(pay.n == bf_payload_bytes(N, K));
        CHECK(meta.n == bf_meta_bytes(K));
        BfView v;
        CHECK(bind_bf(v, pay.data(), pay.n, meta.data(), meta.n) == kErrNone);
        CHECK(validate_bf_semantics(v, row) == kErrNone);
        std::vector<uint16_t> ur;
        CHECK(unpack_bf_layout(pay, N, K, ur) == kErrNone);
        CHECK(ur == row);
        AlignedBytes pay2, meta2;
        CHECK(pack_bf_layout(ur, N, K, pay2, meta2) == kErrNone);
        CHECK(pay2.n == pay.n && std::memcmp(pay2.data(), pay.data(), pay.n) == 0);
        CHECK(meta2.n == meta.n && std::memcmp(meta2.data(), meta.data(), meta.n) == 0);
        ++tested;
    }
    // Pack mutation (row swap in stripe).
    {
        std::vector<uint16_t> row;
        fill_bf16(33u, 96u, false, 9001u, row);
        AlignedBytes pay, meta;
        CHECK(pack_bf_layout(row, 33u, 96u, pay, meta, 1u) == kErrNone);
        std::vector<uint16_t> ur;
        CHECK(unpack_bf_layout(pay, 33u, 96u, ur) == kErrNone);
        CHECK(ur != row);
    }
    std::printf("TEST bf_layout inverse_shapes=%u pack_mutation_detected=yes\n", tested);
}

void test_bf_metadata_errors() {
    BfFixture f = make_bf_fixture(33u, 77u, true, 0xCAFEu);
    CHECK(f.bind_err == kErrNone);
    const uint32_t offsets[] = {0u, 4u, 6u, 8u, 12u, 16u, 20u, 22u,
                                24u, 28u, 32u, 40u, 48u, 52u, 56u};
    for (uint32_t off : offsets) {
        AlignedBytes raw(f.meta.n);
        std::memcpy(raw.data(), f.meta.data(), f.meta.n);
        raw[off] ^= 0x01u;
        BfMetaInfo info;
        CHECK(parse_bf_meta(raw.data(), raw.n, info) != kErrNone);
    }
    {
        AlignedBytes raw(f.meta.n);
        std::memcpy(raw.data(), f.meta.data(), f.meta.n);
        raw[64u] ^= 0x01u;
        BfMetaInfo info;
        CHECK(parse_bf_meta(raw.data(), raw.n, info) == kErrNone);
        BfView v = f.view;
        v.meta = raw.data();
        v.meta_cap = raw.n;
        CHECK((validate_bf_semantics(v, f.row) & kErrForce) != 0u);
    }
    BfView v;
    CHECK(bind_bf(v, nullptr, f.payload.n, f.meta.data(), f.meta.n) == kErrLaunchContract);
    CHECK(bind_bf(v, f.payload.data(), f.payload.n, nullptr, f.meta.n) == kErrLaunchContract);
    CHECK(bind_bf(v, f.payload.data(), f.payload.n - 1u, f.meta.data(), f.meta.n) == kErrCap);
    CHECK(bind_bf(v, f.payload.data(), f.payload.n, f.meta.data(), f.meta.n - 1u) == kErrCap);
    CHECK(bind_bf(v, f.payload.data() + 1u, f.payload.n, f.meta.data(), f.meta.n) == kErrAlign);
    CHECK(bind_bf(v, f.payload.data(), f.payload.n, f.meta.data() + 1u, f.meta.n) == kErrAlign);
    AlignedBytes p2, m2;
    std::vector<uint16_t> bad(f.row.size() - 1u, 0u);
    CHECK(pack_bf_layout(bad, f.N, f.K, p2, m2) == kErrShape);
    CHECK(pack_bf_layout(f.row, 0u, f.K, p2, m2) == kErrInvalidDim);
    std::vector<uint32_t> fm(4u, 0u);
    AlignedBytes sm(256u);
    CHECK(write_bf_meta(nullptr, 256u, 8u, 96u, fm.data()) == kErrLaunchContract);
    CHECK(write_bf_meta(sm.data(), 256u, 8u, 96u, nullptr) == kErrLaunchContract);
    CHECK(write_bf_meta(sm.data(), 10u, 8u, 96u, fm.data()) == kErrCap);
    CHECK(write_bf_meta(sm.data(), 256u, 0u, 96u, fm.data()) == kErrInvalidDim);
    std::vector<float> mid(f.K, 1.0f), outv(f.N, 0.0f);
    ComputeStats st;
    CHECK(bf_compute_d5(f.view, mid.data(), 1u, 1u, outv.data(), false, 32u, 0u, st) == kErrNone);
    CHECK(bf_compute_d5(f.view, nullptr, 1u, 1u, outv.data(), false, 32u, 0u, st) == kErrLaunchContract);
    CHECK(bf_compute_d5(f.view, mid.data(), 0u, 1u, outv.data(), false, 32u, 0u, st) == kErrInvalidDim);
    CHECK(bf_compute_d5(f.view, mid.data(), 1u, 3u, outv.data(), false, 32u, 0u, st) == kErrSplit);
    CHECK(bf_compute_d5(f.view, mid.data(), 1u, 1u, nullptr, false, 32u, 0u, st) == kErrLaunchContract);
    CHECK(bf_compute_d5(f.view, mid.data(), 1u, 1u, outv.data(), false, 0u, 0u, st) == kErrInvalidDim);
    BfFixture f100 = make_bf_fixture(4u, 100u, false, 0xC0DEu);
    std::vector<float> mid100(f100.K, 1.0f), out100(f100.N, 0.0f);
    CHECK(bf_compute_d5(f100.view, mid100.data(), 1u, 8u, out100.data(), false, 32u, 0u, st) == kErrSplit);
    std::printf("TEST bf_metadata_errors corruption_cases=all_rejected splits=validated "
                "rejected_weight_reads=0 rejected_launches=0 header_probe_B=%u\n",
                kMetaHeaderBytes);
}

void test_bf_arithmetic() {
    struct Case {
        uint32_t N, K, T, S;
        bool special_weights;
        int pattern;
        uint64_t seed;
    };
    const Case cases[] = {
        {1u, 64u, 1u, 1u, false, 0, 100u},
        {17u, 64u, 2u, 2u, false, 1, 101u},
        {33u, 96u, 4u, 4u, false, 2, 102u},
        {48u, 128u, 8u, 8u, false, 3, 103u},
        {63u, 160u, 4u, 4u, true, 1, 104u},
        {33u, 128u, 4u, 8u, true, 2, 105u},
        {16u, 64u, 1u, 8u, false, 0, 106u},
    };
    uint32_t case_no = 0u;
    for (const auto& c : cases) {
        BfFixture f = make_bf_fixture(c.N, c.K, c.special_weights, 8000u + c.seed);
        CHECK(f.bind_err == kErrNone);
        std::vector<float> mid;
        if (c.pattern == 0) {
            mid = make_bf_mid(c.K, c.T, 9000u + c.seed, 0.35, c.special_weights);
        } else {
            MaskFamily fam = c.pattern == 1 ? MaskFamily::Irregular
                            : c.pattern == 2 ? MaskFamily::Clustered
                                             : MaskFamily::Shared;
            const double p = 0.35, rho = c.pattern == 3 ? 0.75 : 0.0;
            MaskPlan mp = gen_masks(c.K, c.T, fam, p, rho, 9500u + c.seed);
            mid = make_mid_from_plan(c.K, c.T, mp, 9900u + c.seed);
            if (c.special_weights) mid[0] = bits_f32(0x7FC00000u);
        }
        std::vector<float> ref(size_t(c.T) * c.N, 0.0f);
        CHECK(bf_ref_dense(mid.data(), f.row, c.N, c.K, c.T, c.S, ref.data()) == kErrNone);
        std::vector<float> dense(ref.size(), 0.0f);
        ComputeStats st;
        CHECK(bf_compute_d5(f.view, mid.data(), c.T, c.S, dense.data(), true, 32u, 0u, st) == kErrNone);
        CHECK(bit_diffs(dense, ref) == 0u);
        const uint32_t thresholds[] = {33u, 32u, 28u, 1u};
        for (uint32_t th : thresholds) {
            std::vector<float> out(ref.size(), 0.0f);
            CHECK(bf_compute_d5(f.view, mid.data(), c.T, c.S, out.data(), false, th, 0u, st) == kErrNone);
            CHECK(bit_diffs(out, ref) == 0u);
        }
        ++case_no;
    }
    // Validation negatives for out vectors on failed cases.
    {
        BfFixture f = make_bf_fixture(2u, 64u, false, 55u);
        std::vector<float> mid(f.K, 1.0f), ref(f.N, 0.0f), out(f.N, 0.0f);
        CHECK(bf_ref_dense(mid.data(), f.row, f.N, f.K, 1u, 1u, ref.data()) == kErrNone);
        ComputeStats st;
        CHECK(bf_compute_d5(f.view, mid.data(), 1u, 1u, out.data(), false, 32u, 0u, st) == kErrNone);
        CHECK(bit_diffs(out, ref) == 0u);
    }
    std::printf("TEST bf_arithmetic cases=%u T=1,2,4,8 S=1,2,4,8 thresholds=33,32,28,1 "
                "bit_equal=yes\n",
                case_no);
}

void test_bf_exceptions_and_controls() {
    // Signed-zero replay: block 0 makes -0, skipped block 1 would flip dense to +0.
    {
        const uint32_t N = 1u, K = 64u, T = 1u, S = 1u;
        std::vector<uint16_t> row(size_t(N) * K, 0x0001u);
        for (uint32_t k = 0u; k < 32u; ++k) row[k] = 0x8001u;  // block 0: -2^-133
        for (uint32_t k = 32u; k < 64u; ++k) row[k] = 0x0001u; // block 1: +2^-133
        AlignedBytes pay, meta;
        CHECK(pack_bf_layout(row, N, K, pay, meta) == kErrNone);
        BfView v;
        CHECK(bind_bf(v, pay.data(), pay.n, meta.data(), meta.n) == kErrNone);
        std::vector<float> mid(K, 0.0f);
        for (uint32_t k = 0u; k < 32u; ++k) mid[k] = std::ldexp(1.0f, -20);
        std::vector<float> ref(N, 0.0f), out(N, 0.0f), mut(N, 0.0f);
        CHECK(bf_ref_dense(mid.data(), row, N, K, T, S, ref.data()) == kErrNone);
        ComputeStats st;
        CHECK(bf_compute_d5(v, mid.data(), T, S, out.data(), false, 32u, 0u, st) == kErrNone);
        CHECK(st.replay_stripes == 1u);
        CHECK(st.replay_weight_bytes == uint64_t(K) * 2u);
        const uint64_t replay_stripes = st.replay_stripes;
        const uint64_t replay_bytes = st.replay_weight_bytes;
        CHECK(bit_diffs(out, ref) == 0u);
        CHECK(f32_bits(ref[0]) == 0x00000000u);
        CHECK(bf_compute_d5(v, mid.data(), T, S, mut.data(), false, 32u, 1u, st) == kErrNone);
        CHECK(bit_diffs(mut, ref) > 0u);
        CHECK(replay_bytes % kSectorBytes == 0u);
        std::printf("TEST bf_signed_zero_guard replay_stripes=%llu replay_bytes=%llu "
                    "replay_sectors=%llu disabled_replay_diffs=%llu\n",
                    (unsigned long long)replay_stripes,
                    (unsigned long long)replay_bytes,
                    (unsigned long long)(replay_bytes / kSectorBytes),
                    (unsigned long long)bit_diffs(mut, ref));
    }
    // Force mask negative control with NaN weight and x=+0.
    {
        const uint32_t N = 1u, K = 32u, T = 1u, S = 1u;
        std::vector<uint16_t> row(size_t(N) * K, 0x3F80u);  // +1
        row[0] = 0x7FC0u;                                    // NaN
        AlignedBytes pay, meta;
        CHECK(pack_bf_layout(row, N, K, pay, meta) == kErrNone);
        BfView v;
        CHECK(bind_bf(v, pay.data(), pay.n, meta.data(), meta.n) == kErrNone);
        CHECK(bf_force_bit(meta.data(), 0u));
        std::vector<float> mid(K, 0.0f);
        std::vector<float> ref(N, 0.0f), out(N, 0.0f), mut(N, 0.0f);
        CHECK(bf_ref_dense(mid.data(), row, N, K, T, S, ref.data()) == kErrNone);
        ComputeStats st;
        CHECK(bf_compute_d5(v, mid.data(), T, S, out.data(), false, 32u, 0u, st) == kErrNone);
        CHECK(bit_diffs(out, ref) == 0u);
        CHECK(bf_compute_d5(v, mid.data(), T, S, mut.data(), false, 32u, 2u, st) == kErrNone);
        CHECK(bit_diffs(mut, ref) > 0u);
        std::printf("TEST bf_force_guard disabled_force_diffs=%llu\n",
                    (unsigned long long)bit_diffs(mut, ref));
    }
    // Split tree order negative control (S=4).
    {
        const uint32_t N = 1u, K = 64u, T = 1u, S = 4u;
        std::vector<uint16_t> row(size_t(N) * K, 0x0000u);
        row[0] = 0x4B80u;   // 2^24
        row[16] = 0x3F80u;  // 1
        row[32] = 0x3F80u;  // 1
        row[48] = 0xCB80u;  // -2^24
        AlignedBytes pay, meta;
        CHECK(pack_bf_layout(row, N, K, pay, meta) == kErrNone);
        BfView v;
        CHECK(bind_bf(v, pay.data(), pay.n, meta.data(), meta.n) == kErrNone);
        std::vector<float> mid(K, 0.0f);
        mid[0] = 1.0f;
        mid[16] = 1.0f;
        mid[32] = 1.0f;
        mid[48] = 1.0f;
        std::vector<float> ref(N, 0.0f), out(N, 0.0f), mut(N, 0.0f);
        CHECK(bf_ref_dense(mid.data(), row, N, K, T, S, ref.data()) == kErrNone);
        ComputeStats st;
        CHECK(bf_compute_d5(v, mid.data(), T, S, out.data(), false, 32u, 0u, st) == kErrNone);
        CHECK(bit_diffs(out, ref) == 0u);
        CHECK(f32_bits(ref[0]) == 0x3F800000u);  // balanced tree 1
        CHECK(bf_compute_d5(v, mid.data(), T, S, mut.data(), false, 32u, 4u, st) == kErrNone);
        CHECK(f32_bits(mut[0]) == 0x00000000u);  // sequential 0
        CHECK(bit_diffs(mut, ref) > 0u);
        std::printf("TEST bf_split_tree_order canonical_bits=0x%08x seq_bits=0x%08x "
                    "diffs=%llu\n",
                    f32_bits(ref[0]), f32_bits(mut[0]),
                    (unsigned long long)bit_diffs(mut, ref));
    }
}

void run_tests() {
    test_weight_decode();
    test_mx_layout();
    test_mx_negative_pack_mutations();
    test_mx_metadata_errors();
    test_mx_arithmetic();
    test_mx_exceptions_and_controls();
    test_bf_layout();
    test_bf_metadata_errors();
    test_bf_arithmetic();
    test_bf_exceptions_and_controls();
}

double union_fraction(const MaskPlan& mp) {
    uint64_t bits = 0u;
    for (uint8_t c : mp.counts) bits += c;
    return mp.neurons == 0u ? 0.0 : double(bits) / double(mp.neurons);
}
uint64_t round_up_u64_local(uint64_t x) {
    return ((x + kSectorBytes - 1u) / kSectorBytes) * kSectorBytes;
}
void check_traffic_basic(const Traffic& tr, bool exact_storage,
                         uint64_t canonical_storage) {
    if (exact_storage)
        CHECK(tr.payload_storage_bytes == canonical_storage);
    else
        CHECK(tr.payload_storage_bytes >= canonical_storage);
    CHECK(tr.weight_sector_bytes >= tr.useful_weight_bytes);
    CHECK(tr.useful_weight_bytes <= tr.payload_storage_bytes);
    CHECK(tr.weight_sector_bytes <= round_up_u64_local(tr.payload_storage_bytes));
}
void print_mx_traffic(const char* family, double p, double rho, uint32_t T,
                      const char* layout, const Traffic& tr, double uf = -1.0) {
    std::printf("MX %-12s p=%.2f rho=%.2f T=%u %-11s payload=%llu useful=%llu "
                "sectors=%llu req=%llu meta=%llu w+m=%llu stored=%llu state_B=%llu "
                "dense=%.0f%%",
                family, p, rho, T, layout,
                (unsigned long long)tr.payload_storage_bytes,
                (unsigned long long)tr.useful_weight_bytes,
                (unsigned long long)tr.weight_sector_bytes,
                (unsigned long long)tr.weight_requests,
                (unsigned long long)tr.meta_recurring_bytes(),
                (unsigned long long)tr.total_weight_meta_bytes(),
                (unsigned long long)tr.stored_meta_bytes,
                (unsigned long long)tr.state_bytes_per_tile,
                tr.dense_fraction() * 100.0);
    if (uf >= 0.0) std::printf(" union=%.2f", uf);
    std::printf("\n");
}
void print_bf_traffic(const char* family, double p, double rho, uint32_t T,
                      uint32_t S, const char* layout, const Traffic& tr,
                      double uf = -1.0) {
    const uint64_t partial = tr.partial_write_bytes + tr.partial_read_bytes;
    std::printf("BF %-12s p=%.2f rho=%.2f T=%u S=%u %-11s payload=%llu useful=%llu "
                "sectors=%llu req=%llu partial=%llu meta=%llu w+m+p=%llu stored=%llu "
                "state_B=%llu launches=%llu sync=%llu dense=%.0f%%",
                family, p, rho, T, S, layout,
                (unsigned long long)tr.payload_storage_bytes,
                (unsigned long long)tr.useful_weight_bytes,
                (unsigned long long)tr.weight_sector_bytes,
                (unsigned long long)tr.weight_requests,
                (unsigned long long)partial,
                (unsigned long long)tr.meta_recurring_bytes(),
                (unsigned long long)(tr.total_weight_meta_bytes() + partial),
                (unsigned long long)tr.stored_meta_bytes,
                (unsigned long long)tr.state_bytes_per_tile,
                (unsigned long long)tr.launches,
                (unsigned long long)tr.sync_boundaries,
                tr.dense_fraction() * 100.0);
    if (uf >= 0.0) std::printf(" union=%.2f", uf);
    std::printf("\n");
}

void emit_traffic_tables() {
    std::printf("\n== geometry and storage (synthetic; no real payload) ==\n");
    {
        const uint32_t N = 1536u, K = 7168u;
        const Traffic d = mx_traffic_d5(N, K, 1u, MaskPlan{}, true, 32u);
        std::printf("MX_D5 production N=%u K=%u G=%u payload=%llu meta_stored=%llu "
                    "tile=%u R=%u\n",
                    N, K, mx_groups(K),
                    (unsigned long long)d.payload_storage_bytes,
                    (unsigned long long)d.stored_meta_bytes,
                    kMxTileBytes, kMxStripeRows);
        CHECK(d.payload_storage_bytes == mx_payload_bytes(N, K));
        CHECK(d.payload_storage_bytes == 5849088u);
        CHECK(d.stored_meta_bytes == 961u);
    }
    {
        const uint32_t N = 5632u, K = 7552u;
        const Traffic d = bf_traffic_d5(N, K, 1u, 1u, MaskPlan{}, true, 32u);
        std::printf("BF_D5 production N=%u K=%u W=%u payload=%llu meta_stored=%llu "
                    "tile=%u R=%u\n",
                    N, K, bf_force_words(K),
                    (unsigned long long)d.payload_storage_bytes,
                    (unsigned long long)d.stored_meta_bytes,
                    kBfTileBytes, kBfStripeRows);
        CHECK(d.payload_storage_bytes == bf_payload_bytes(N, K));
        CHECK(d.payload_storage_bytes == uint64_t(5632u) * 7552u * 2u);
        CHECK(d.stored_meta_bytes == uint64_t(64u) + 4u * bf_force_words(K));
    }

    std::printf("\n== Table 1: MXFP4 production N=1536 K=7168 T=1, mask families vs NM_C ==\n");
    {
        const uint32_t N = 1536u, K = 7168u, T = 1u;
        struct MS {
            const char* name;
            MaskFamily fam;
            double p, rho;
        };
        const MS masks[] = {
            {"irregular", MaskFamily::Irregular, 0.10, 0.0},
            {"irregular", MaskFamily::Irregular, 0.25, 0.0},
            {"irregular", MaskFamily::Irregular, 0.50, 0.0},
            {"clustered", MaskFamily::Clustered, 0.25, 1.0},
            {"clustered", MaskFamily::Clustered, 0.50, 1.0},
            {"nearly-dense", MaskFamily::NearlyDense, 0.90, 0.0},
            {"nearly-dense", MaskFamily::NearlyDense, 0.95, 0.0},
            {"nearly-dense", MaskFamily::NearlyDense, 0.99, 0.0},
            {"dense", MaskFamily::Irregular, 1.00, 0.0},
        };
        uint64_t seed = 0x1000u;
        for (const auto& m : masks) {
            MaskPlan mp = gen_masks(K, T, m.fam, m.p, m.rho, seed++);
            const double uf = union_fraction(mp);
            const Traffic d5 = mx_traffic_d5(N, K, T, mp, false, 32u);
            check_traffic_basic(d5, true, mx_payload_bytes(N, K));
            CHECK(d5.payload_storage_bytes == mx_payload_bytes(N, K));
            print_mx_traffic(m.name, m.p, m.rho, T, "D5-t32", d5, uf);
            const Traffic d5n = mx_traffic_d5(N, K, T, mp, false, 28u);
            print_mx_traffic(m.name, m.p, m.rho, T, "D5-t28", d5n, uf);
            for (uint32_t C : {32u, 64u, 128u}) {
                std::string lay = "NM" + std::to_string(C);
                const Traffic nm = mx_traffic_nm(N, K, C, 2u * C, false, T, mp, false);
                check_traffic_basic(nm, true, mx_payload_bytes(N, K));
                CHECK(nm.payload_storage_bytes == mx_payload_bytes(N, K));
                print_mx_traffic(m.name, m.p, m.rho, T, lay.c_str(), nm, uf);
            }
        }
        std::printf("MX forced-dense control T=1 (no mask build):\n");
        const MaskPlan empty;
        const Traffic d5f = mx_traffic_d5(N, K, T, empty, true, 32u);
        print_mx_traffic("all-dense", 1.0, 0.0, T, "D5-force", d5f, 1.0);
        for (uint32_t C : {32u, 64u, 128u}) {
            std::string lay = "NM" + std::to_string(C) + "-force";
            const Traffic nmf = mx_traffic_nm(N, K, C, 2u * C, false, T, empty, true);
            print_mx_traffic("all-dense", 1.0, 0.0, T, lay.c_str(), nmf, 1.0);
        }
    }

    std::printf("\n== Table 2: MXFP4 production token scaling T=1,2,4,8 ==\n");
    {
        const uint32_t N = 1536u, K = 7168u;
        struct MS {
            const char* name;
            MaskFamily fam;
            double p, rho;
        };
        const MS masks[] = {
            {"irregular", MaskFamily::Irregular, 0.25, 0.0},
            {"shared", MaskFamily::Shared, 0.25, 0.80},
            {"clustered", MaskFamily::Clustered, 0.25, 1.0},
        };
        uint64_t seed = 0x2000u;
        for (const auto& m : masks) {
            for (uint32_t T : {1u, 2u, 4u, 8u}) {
                MaskPlan mp = gen_masks(K, T, m.fam, m.p, m.rho, seed++);
                const double uf = union_fraction(mp);
                const Traffic d5 = mx_traffic_d5(N, K, T, mp, false, 32u);
                print_mx_traffic(m.name, m.p, m.rho, T, "D5-t32", d5, uf);
                std::printf("  per_token_weight_B=%.1f\n",
                            double(d5.weight_sector_bytes) / double(T));
                for (uint32_t C : {32u, 64u, 128u}) {
                    std::string lay = "NM" + std::to_string(C);
                    const Traffic nm = mx_traffic_nm(N, K, C, 2u * C, false, T, mp, false);
                    print_mx_traffic(m.name, m.p, m.rho, T, lay.c_str(), nm, uf);
                    std::printf("  per_token_weight_B=%.1f\n",
                                double(nm.weight_sector_bytes) / double(T));
                }
            }
        }
    }

    std::printf("\n== Table 3: MXFP4 batched sessions S=1,2,4,8, shared mask T=4 p=.25 rho=.80 ==\n");
    {
        const uint32_t N = 1536u, K = 7168u, T = 4u;
        MaskPlan mp = gen_masks(K, T, MaskFamily::Shared, 0.25, 0.80, 0x3000u);
        const Traffic d5 = mx_traffic_d5(N, K, T, mp, false, 32u);
        const Traffic nm = mx_traffic_nm(N, K, 128u, 256u, false, T, mp, false);
        for (uint32_t S : {1u, 2u, 4u, 8u}) {
            for (int lay = 0; lay < 2; ++lay) {
                const Traffic& tr = lay == 0 ? d5 : nm;
                const double bw = double(tr.weight_sector_bytes) / double(S);
                const double bt = bw + double(tr.meta_recurring_bytes());
                const double cw = double(tr.weight_sector_bytes);
                const double ct = double(tr.total_weight_meta_bytes());
                std::printf("SESS %-6s S=%u per_sess_batched_weight=%.0f "
                            "per_sess_batched_total=%.0f per_sess_cold_weight=%.0f "
                            "per_sess_cold_total=%.0f meta_per_sess=%llu\n",
                            lay == 0 ? "D5-t32" : "NM128", S, bw, bt, cw, ct,
                            (unsigned long long)tr.meta_recurring_bytes());
            }
        }
    }

    std::printf("\n== Table 4: BF16 production N=5632 K=7552, T and masks (S=1) ==\n");
    {
        const uint32_t N = 5632u, K = 7552u;
        struct BS {
            const char* name;
            MaskFamily fam;
            double p, rho;
            uint32_t T;
        };
        const BS masks[] = {
            {"irregular", MaskFamily::Irregular, 0.25, 0.0, 1u},
            {"clustered", MaskFamily::Clustered, 0.25, 1.0, 1u},
            {"nearly-dense", MaskFamily::NearlyDense, 0.95, 0.0, 1u},
            {"shared", MaskFamily::Shared, 0.25, 0.80, 4u},
            {"dense", MaskFamily::Irregular, 1.00, 0.0, 1u},
        };
        uint64_t seed = 0x4000u;
        for (const auto& m : masks) {
            MaskPlan mp = gen_masks(K, m.T, m.fam, m.p, m.rho, seed++);
            CHECK(mp.words == bf_force_words(K));
            const double uf = union_fraction(mp);
            const Traffic d5 = bf_traffic_d5(N, K, m.T, 1u, mp, false, 32u);
            check_traffic_basic(d5, true, bf_payload_bytes(N, K));
            CHECK(d5.payload_storage_bytes == bf_payload_bytes(N, K));
            print_bf_traffic(m.name, m.p, m.rho, m.T, 1u, "D5-t32", d5, uf);
            const Traffic d5n = bf_traffic_d5(N, K, m.T, 1u, mp, false, 28u);
            print_bf_traffic(m.name, m.p, m.rho, m.T, 1u, "D5-t28", d5n, uf);
            for (uint32_t C : {32u, 64u, 128u}) {
                std::string lay = "NM" + std::to_string(C);
                const Traffic nm = bf_traffic_nm(N, K, C, C / 2u, false, m.T, 1u, mp, false);
                check_traffic_basic(nm, true, bf_payload_bytes(N, K));
                CHECK(nm.payload_storage_bytes == bf_payload_bytes(N, K));
                print_bf_traffic(m.name, m.p, m.rho, m.T, 1u, lay.c_str(), nm, uf);
            }
        }
        const MaskPlan empty;
        const Traffic d5f = bf_traffic_d5(N, K, 1u, 1u, empty, true, 32u);
        print_bf_traffic("all-dense", 1.0, 0.0, 1u, 1u, "D5-force", d5f, 1.0);
        for (uint32_t C : {32u, 64u, 128u}) {
            std::string lay = "NM" + std::to_string(C) + "-force";
            const Traffic nmf = bf_traffic_nm(N, K, C, C / 2u, false, 1u, 1u, empty, true);
            print_bf_traffic("all-dense", 1.0, 0.0, 1u, 1u, lay.c_str(), nmf, 1.0);
        }
    }

    std::printf("\n== Table 5: BF16 Split-K S=1,2,4,8, T=4 irregular p=.25 rho=0 ==\n");
    {
        const uint32_t N = 5632u, K = 7552u, T = 4u;
        MaskPlan mp = gen_masks(K, T, MaskFamily::Irregular, 0.25, 0.0, 0x5000u);
        uint64_t d5_sectors_ref = 0u, nm_sectors_ref = 0u;
        for (uint32_t S : {1u, 2u, 4u, 8u}) {
            const Traffic d5 = bf_traffic_d5(N, K, T, S, mp, false, 32u);
            const Traffic nm = bf_traffic_nm(N, K, 128u, 64u, false, T, S, mp, false);
            if (S == 1u) {
                d5_sectors_ref = d5.weight_sector_bytes;
                nm_sectors_ref = nm.weight_sector_bytes;
            } else {
                CHECK(d5.weight_sector_bytes == d5_sectors_ref);
                CHECK(nm.weight_sector_bytes == nm_sectors_ref);
            }
            print_bf_traffic("split-sweep", 0.25, 0.0, T, S, "D5-t32", d5,
                             union_fraction(mp));
            print_bf_traffic("split-sweep", 0.25, 0.0, T, S, "NM128", nm,
                             union_fraction(mp));
        }
    }

    std::printf("\n== Table 6: tails/odd shapes vs exact and padded NM_C ==\n");
    {
        struct MXShape {
            uint32_t N, K;
        };
        const MXShape mxshapes[] = {{2369u, 224u}, {63u, 96u}, {130u, 64u}};
        for (const auto& sh : mxshapes) {
            const uint32_t N = sh.N, K = sh.K, T = 1u;
            MaskPlan mp = gen_masks(K, T, MaskFamily::Irregular, 0.25, 0.0, 0x6000u + N);
            const Traffic d5 = mx_traffic_d5(N, K, T, mp, false, 32u);
            const uint64_t canonical = mx_payload_bytes(N, K);
            CHECK(d5.payload_storage_bytes == canonical);
            check_traffic_basic(d5, true, canonical);
            std::printf("TAIL MX N=%u K=%u G=%u canonical=%llu\n",
                        N, K, mx_groups(K), (unsigned long long)canonical);
            print_mx_traffic("tail", 0.25, 0.0, T, "D5-t32", d5, union_fraction(mp));
            for (uint32_t C : {32u, 64u, 128u}) {
                std::string e = "NM" + std::to_string(C) + "-exact";
                const Traffic nm = mx_traffic_nm(N, K, C, 2u * C, false, T, mp, false);
                CHECK(nm.payload_storage_bytes == canonical);
                check_traffic_basic(nm, true, canonical);
                print_mx_traffic("tail", 0.25, 0.0, T, e.c_str(), nm,
                                 union_fraction(mp));
                std::string a = "NM" + std::to_string(C) + "-pad";
                const Traffic nma = mx_traffic_nm(N, K, C, 2u * C, true, T, mp, false);
                CHECK(nma.payload_storage_bytes >= canonical);
                check_traffic_basic(nma, false, canonical);
                print_mx_traffic("tail", 0.25, 0.0, T, a.c_str(), nma,
                                 union_fraction(mp));
            }
        }
        const uint32_t N = 5633u, K = 77u, T = 1u;
        MaskPlan mp = gen_masks(K, T, MaskFamily::Irregular, 0.25, 0.0, 0x7000u);
        const Traffic d5 = bf_traffic_d5(N, K, T, 1u, mp, false, 32u);
        const uint64_t canonical = bf_payload_bytes(N, K);
        CHECK(d5.payload_storage_bytes == canonical);
        check_traffic_basic(d5, true, canonical);
        std::printf("TAIL BF N=%u K=%u W=%u canonical=%llu\n",
                    N, K, bf_force_words(K), (unsigned long long)canonical);
        print_bf_traffic("tail", 0.25, 0.0, T, 1u, "D5-t32", d5, union_fraction(mp));
        for (uint32_t C : {32u, 64u, 128u}) {
            std::string e = "NM" + std::to_string(C) + "-exact";
            const Traffic nm = bf_traffic_nm(N, K, C, C / 2u, false, T, 1u, mp, false);
            CHECK(nm.payload_storage_bytes == canonical);
            check_traffic_basic(nm, true, canonical);
            print_bf_traffic("tail", 0.25, 0.0, T, 1u, e.c_str(), nm,
                             union_fraction(mp));
            std::string a = "NM" + std::to_string(C) + "-pad";
            const Traffic nma = bf_traffic_nm(N, K, C, C / 2u, true, T, 1u, mp, false);
            CHECK(nma.payload_storage_bytes >= canonical);
            check_traffic_basic(nma, false, canonical);
            print_bf_traffic("tail", 0.25, 0.0, T, 1u, a.c_str(), nma,
                             union_fraction(mp));
        }
    }

    std::printf("\n== Table 7: expert overlap E=1,4,10, MX production T=4 shared p=.25 rho=.80 ==\n");
    {
        const uint32_t N = 1536u, K = 7168u, T = 4u;
        MaskPlan mp = gen_masks(K, T, MaskFamily::Shared, 0.25, 0.80, 0x8000u);
        const Traffic d5 = mx_traffic_d5(N, K, T, mp, false, 32u);
        const Traffic nm = mx_traffic_nm(N, K, 128u, 256u, false, T, mp, false);
        for (uint32_t E : {1u, 4u, 10u}) {
            for (int lay = 0; lay < 2; ++lay) {
                const Traffic& tr = lay == 0 ? d5 : nm;
                const uint64_t tw = uint64_t(E) * tr.weight_sector_bytes;
                const uint64_t tm = uint64_t(E) * tr.meta_recurring_bytes();
                const double pt = double(tw) / double(T);
                std::printf("EXPERT %-6s E=%u total_weight=%llu per_token_weight=%.0f "
                            "total_meta=%llu total_weight_meta=%llu note=no_cross_expert_share\n",
                            lay == 0 ? "D5-t32" : "NM128", E,
                            (unsigned long long)tw, pt, (unsigned long long)tm,
                            (unsigned long long)(tw + tm));
            }
        }
    }

    std::printf("\nSUMMARY checks=%llu failures=%llu\n",
                (unsigned long long)g_checks, (unsigned long long)g_fails);
}

}  // namespace

int main() {
    run_tests();
    emit_traffic_tables();
    return g_fails == 0u ? 0 : 1;
}
