#pragma once
// Lossless BF16 squared-ReLU fixed-trunk W2 v2 specification.
//
// Target geometry: N = 5632 output rows (11,264 B per neuron), K <= 7552
// FFN neurons, native BF16 bits unchanged. Layout is the exact lossless
// transpose W_col[k, n] of row-major W[n, k]. Every neuron row is a multiple
// of 512 B = 32 lanes x 16 B (uint4 = 8 BF16 values per lane).
//
// Canonical arithmetic contract:
//   * fixed Split-K with S = kSplits splits, K divisible by S;
//   * partial(s, t, n) accumulates k in [s*K/S, (s+1)*K/S) in ascending
//     order from +0.0f with strict IEEE-754 FMA on widened BF16 weights;
//   * final output reduces partials in the fixed balanced tree order
//     ((p0+p1)+(p2+p3)) + ... with strict IEEE-754 FP32 adds;
//   * skipping a neuron is allowed only for x == +0.0 (bits 0x00000000)
//     on a column whose BF16 weights are all finite. A partial whose
//     gated result is -0.0 or NaN is replayed densely over that split,
//     which makes the gated output bit-identical to the dense output:
//     for finite w, fma(w, +0.0f, acc) equals acc bit-for-bit except when
//     acc is -0.0 and sign(w) is positive (then -0.0 becomes +0.0), and
//     NaN payloads may be rewritten; dense replay covers both cases.
// No FP64 anywhere. Device code is strict IEEE, wave32 only.

#if defined(__FAST_MATH__)
#error "bf16_relu2_w2_v2 requires strict IEEE float semantics"
#endif
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

#if defined(__HIPCC__) || defined(__HIP__) || defined(__HIP_DEVICE_COMPILE__)
#define W2V2_HD __host__ __device__ __forceinline__
#else
#define W2V2_HD inline
#endif

namespace w2v2 {

inline constexpr uint32_t kN = 5632u;
inline constexpr uint32_t kMaxK = 7552u;
inline constexpr uint32_t kLanes = 32u;
inline constexpr uint32_t kRowsPerLane = 8u;
inline constexpr uint32_t kWaveRows = kLanes * kRowsPerLane;  // 256 rows = 512 B
inline constexpr uint32_t kMaxRowTiles = kN / kWaveRows;      // 22
inline constexpr uint32_t kBlockThreads = 128u;
inline constexpr uint32_t kBlockWaves = kBlockThreads / kLanes;  // 4
inline constexpr uint32_t kSplits = 16u;
inline constexpr uint32_t kMaxSplits = 128u;
inline constexpr uint32_t kReductionThreads = 128u;

// Mistral 5 Flash W2 geometry reported in LA-DEC5: 4 dense layers and 36
// shared-expert layers, each tensor-parallel sharded across 3 ranks.
inline constexpr uint32_t kDenseShardK[3] = {7552u, 7552u, 7424u};
inline constexpr uint32_t kSharedShardK[3] = {2432u, 2432u, 2304u};
inline constexpr uint32_t kDenseLayers = 4u;
inline constexpr uint32_t kSharedLayers = 36u;
inline constexpr uint32_t kTpRanks = 3u;
inline constexpr uint32_t kDenseShardCount = kDenseLayers * kTpRanks;    // 12
inline constexpr uint32_t kSharedShardCount = kSharedLayers * kTpRanks;  // 108

W2V2_HD constexpr uint64_t w_col_bytes(uint32_t N, uint32_t K) {
    return uint64_t(N) * uint64_t(K) * 2ull;
}

inline constexpr uint64_t kDenseW2Bytes =
    uint64_t(kDenseLayers) * uint64_t(kN) *
    (uint64_t(kDenseShardK[0]) + uint64_t(kDenseShardK[1]) +
     uint64_t(kDenseShardK[2])) *
    2ull;
inline constexpr uint64_t kSharedW2Bytes =
    uint64_t(kSharedLayers) * uint64_t(kN) *
    (uint64_t(kSharedShardK[0]) + uint64_t(kSharedShardK[1]) +
     uint64_t(kSharedShardK[2])) *
    2ull;
inline constexpr uint64_t kTrunkW2Bytes = kDenseW2Bytes + kSharedW2Bytes;
static_assert(kDenseW2Bytes == 1015021568ull, "dense W2 byte total");
static_assert(kSharedW2Bytes == 2906652672ull, "shared W2 byte total");
static_assert(kTrunkW2Bytes == 3921674240ull, "trunk W2 byte total");
static_assert(kN % kWaveRows == 0u, "N must be multiple of 256");
static_assert(kMaxK % kSplits == 0u, "max K must be divisible by Split-K");
static_assert(kBlockThreads == kBlockWaves * kLanes, "block layout");

inline constexpr uint32_t kErrNone = 0u;
inline constexpr uint32_t kErrLaunch = 1u << 0;
inline constexpr uint32_t kErrShape = 1u << 1;
inline constexpr uint32_t kErrAlign = 1u << 2;
inline constexpr uint32_t kErrWave32 = 1u << 3;
inline constexpr uint32_t kErrList = 1u << 4;

W2V2_HD constexpr uint32_t ceil_div_u32(uint32_t n, uint32_t d) {
    return d == 0u ? 0u : (n == 0u ? 0u : 1u + (n - 1u) / d);
}
W2V2_HD constexpr bool is_power_of_two(uint32_t x) {
    return x != 0u && (x & (x - 1u)) == 0u;
}
W2V2_HD constexpr bool valid_n(uint32_t N) {
    return N != 0u && N <= kN && (N % kWaveRows) == 0u;
}
W2V2_HD constexpr bool valid_k(uint32_t K) {
    return K != 0u && K <= kMaxK && (K % 128u) == 0u;
}
W2V2_HD constexpr bool valid_shape(uint32_t N, uint32_t K) {
    return valid_n(N) && valid_k(K);
}
W2V2_HD constexpr bool valid_splits(uint32_t K, uint32_t S) {
    return valid_k(K) && S != 0u && S <= kMaxSplits && is_power_of_two(S) &&
           (K % S) == 0u;
}
W2V2_HD constexpr uint32_t force_word_count(uint32_t K) {
    return (K + 31u) / 32u;
}
W2V2_HD constexpr uint32_t split_len(uint32_t K, uint32_t S) {
    return K / S;
}
W2V2_HD constexpr uint32_t split_begin(uint32_t K, uint32_t S, uint32_t s) {
    return s * (K / S);
}
W2V2_HD bool ptr_aligned(const void* p, uintptr_t align) {
    return p != nullptr && align != 0u &&
           ((reinterpret_cast<uintptr_t>(p) & (align - 1u)) == 0u);
}

W2V2_HD uint32_t f32_to_bits(float x) {
    return __builtin_bit_cast(uint32_t, x);
}
W2V2_HD float bits_to_f32(uint32_t u) {
    return __builtin_bit_cast(float, u);
}
W2V2_HD float expand_bf16(uint16_t w) {
    return bits_to_f32(uint32_t(w) << 16);
}
W2V2_HD bool is_nonfinite_bf16(uint16_t w) {
    return (w & 0x7F80u) == 0x7F80u;
}
W2V2_HD bool is_nan_bits(uint32_t b) {
    return (b & 0x7F800000u) == 0x7F800000u && (b & 0x007FFFFFu) != 0u;
}
W2V2_HD uint32_t quiet_nan_bits(uint32_t b) {
    return is_nan_bits(b) ? (b | 0x00400000u) : b;
}
W2V2_HD bool is_nan_f32(float v) {
    return is_nan_bits(f32_to_bits(v));
}
W2V2_HD bool is_neg_zero_bits(uint32_t b) {
    return b == 0x80000000u;
}
W2V2_HD bool is_pos_zero_bits(uint32_t b) {
    return b == 0x00000000u;
}
W2V2_HD bool is_zero_bits(uint32_t b) {
    return (b & 0x7FFFFFFFu) == 0u;
}
W2V2_HD bool needs_dense_replay_bits(uint32_t b) {
    return is_neg_zero_bits(b) || is_nan_bits(b);
}
W2V2_HD bool needs_dense_replay_f32(float v) {
    return needs_dense_replay_bits(f32_to_bits(v));
}
// True iff fma(expand_bf16(w), +0.0f, acc) is guaranteed to preserve the
// exact IEEE-754 bits of acc. Non-finite weights are never skipped because
// the force mask marks the whole column active. For a finite weight, the
// only bit-changing finite case is acc == -0.0 with a positive-sign weight
// (product +0.0 clears the sign); negative-sign weights add -0.0, which is
// identity for every finite/infinite accumulator including -0.0. NaN
// accumulators are excluded here and replayed densely.
W2V2_HD bool skipped_plus_zero_preserves_bits(float acc, uint16_t w) {
    if (is_nonfinite_bf16(w)) return false;
    const uint32_t b = f32_to_bits(acc);
    if (is_nan_bits(b)) return false;
    if (is_neg_zero_bits(b) && ((w >> 15) & 1u) == 0u) return false;
    return true;
}
W2V2_HD bool force_bit_set(const uint32_t* force, uint32_t k) {
    return force != nullptr && ((force[k >> 5] >> (k & 31u)) & 1u) != 0u;
}
W2V2_HD uint32_t active_entry(uint32_t k, uint32_t mask) {
    return k | (mask << 16);
}
W2V2_HD uint32_t entry_k(uint32_t e) {
    return e & 0xFFFFu;
}
W2V2_HD uint32_t entry_mask(uint32_t e) {
    return (e >> 16) & 0xFu;
}

// Host reference NaN policy is deterministic across compilers: if the
// operation yields NaN, propagate the first NaN operand in (a, b, c) order
// with its signaling bit quieted, else the canonical quiet NaN. IEEE-754
// leaves NaN payload selection unspecified, and device dense/gated parity is
// instead guaranteed because gated replays dense partials bit-for-bit before
// the shared reduction kernel. Non-NaN results are strict IEEE round-to-nearest.
W2V2_HD float w2v2_fma(float a, float b, float c) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __fmaf_rn(a, b, c);
#else
    const float r = std::fma(a, b, c);
    if (!is_nan_f32(r)) return r;
    const uint32_t ab = f32_to_bits(a);
    const uint32_t bb = f32_to_bits(b);
    const uint32_t cb = f32_to_bits(c);
    if (is_nan_bits(ab)) return bits_to_f32(quiet_nan_bits(ab));
    if (is_nan_bits(bb)) return bits_to_f32(quiet_nan_bits(bb));
    if (is_nan_bits(cb)) return bits_to_f32(quiet_nan_bits(cb));
    return bits_to_f32(0x7FC00000u);
#endif
}
W2V2_HD float w2v2_add(float a, float b) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __fadd_rn(a, b);
#else
    const float r = a + b;
    if (!is_nan_f32(r)) return r;
    const uint32_t ab = f32_to_bits(a);
    const uint32_t bb = f32_to_bits(b);
    if (is_nan_bits(ab)) return bits_to_f32(quiet_nan_bits(ab));
    if (is_nan_bits(bb)) return bits_to_f32(quiet_nan_bits(bb));
    return bits_to_f32(0x7FC00000u);
#endif
}

// Fixed balanced Split-K reduction tree. For S=16 this is
// (((p0+p1)+(p2+p3)) + ((p4+p5)+(p6+p7))) +
// (((p8+p9)+(p10+p11)) + ((p12+p13)+(p14+p15))).
// Recursion is compile-time and fully inlined, so device reduction needs no
// local array and no scratch memory.
template <uint32_t S>
W2V2_HD float splitk_reduce_tree(const float* base, size_t stride) {
    static_assert(S >= 1u && (S & (S - 1u)) == 0u,
                  "Split-K tree requires a power-of-two split count");
    if constexpr (S == 1u) {
        return base[0];
    } else {
        const float lo = splitk_reduce_tree<S / 2u>(base, stride);
        const float hi =
            splitk_reduce_tree<S / 2u>(base + size_t(S / 2u) * stride, stride);
        return w2v2_add(lo, hi);
    }
}

using U16 = std::span<const uint16_t>;
using U32 = std::span<const uint32_t>;
using F32 = std::span<const float>;

inline void require(bool ok, const char* why) {
    if (!ok) throw std::invalid_argument(why);
}
inline void shape_check(uint32_t N, uint32_t K, size_t count) {
    require(valid_shape(N, K) && count == size_t(N) * size_t(K), "W2 shape");
}
inline void input_check(F32 x, uint32_t K, uint32_t T) {
    require(T >= 1u && T <= 4u && x.size() == size_t(K) * size_t(T),
            "activation shape");
}
inline void force_check(U32 force, uint32_t K) {
    require(force.size() == force_word_count(K), "force mask shape");
}

// Exact lossless transpose W[n, k] -> W_col[k, n]. BF16 bits are copied
// verbatim; no conversion or quantization takes place.
inline std::vector<uint16_t> transpose_bf16(U16 row, uint32_t N, uint32_t K) {
    shape_check(N, K, row.size());
    std::vector<uint16_t> col(size_t(N) * size_t(K));
    for (uint32_t r = 0u; r < N; ++r)
        for (uint32_t k = 0u; k < K; ++k)
            col[size_t(k) * N + r] = row[size_t(r) * K + k];
    return col;
}

inline std::vector<uint32_t> compute_force_bits(U16 row, uint32_t N, uint32_t K) {
    shape_check(N, K, row.size());
    std::vector<uint32_t> force(force_word_count(K), 0u);
    for (uint32_t r = 0u; r < N; ++r)
        for (uint32_t k = 0u; k < K; ++k) {
            const uint16_t w = row[size_t(r) * K + k];
            if (is_nonfinite_bf16(w)) force[k >> 5] |= 1u << (k & 31u);
        }
    return force;
}

inline void pack_w_col(U16 row, uint32_t N, uint32_t K, uint16_t* col,
                       uint32_t* force_bits) {
    shape_check(N, K, row.size());
    require(col != nullptr && force_bits != nullptr, "pack destination");
    const uint32_t fw = force_word_count(K);
    for (uint32_t i = 0u; i < fw; ++i) force_bits[i] = 0u;
    for (uint32_t r = 0u; r < N; ++r)
        for (uint32_t k = 0u; k < K; ++k) {
            const uint16_t w = row[size_t(r) * K + k];
            col[size_t(k) * N + r] = w;
            if (is_nonfinite_bf16(w)) force_bits[k >> 5] |= 1u << (k & 31u);
        }
}

inline void validate_packed(U16 col, U16 row, uint32_t N, uint32_t K,
                            U32 force) {
    shape_check(N, K, row.size());
    require(col.size() == size_t(N) * size_t(K), "packed size");
    force_check(force, K);
    std::vector<uint32_t> expected(force_word_count(K), 0u);
    for (uint32_t r = 0u; r < N; ++r)
        for (uint32_t k = 0u; k < K; ++k) {
            const uint16_t w = row[size_t(r) * K + k];
            require(col[size_t(k) * N + r] == w, "packed BF16 bit mismatch");
            if (is_nonfinite_bf16(w)) expected[k >> 5] |= 1u << (k & 31u);
        }
    for (uint32_t i = 0u; i < expected.size(); ++i)
        require(force[i] == expected[i], "force mask mismatch");
}

// Sorted ascending-k active-neuron union list, identical to the wave32 GPU
// builder. Entry = k | (token_mask << 16). Column is forced for all T tokens
// iff any BF16 weight in that column is non-finite.
inline std::vector<uint32_t> build_active_list_host(F32 x, uint32_t K,
                                                    uint32_t T, U32 force) {
    require(valid_k(K), "W2 K shape");
    require(T >= 1u && T <= 4u && x.size() == size_t(K) * size_t(T),
            "activation shape");
    force_check(force, K);
    std::vector<uint32_t> out;
    out.reserve(K);
    for (uint32_t k = 0u; k < K; ++k) {
        uint32_t mask = force_bit_set(force.data(), k) ? ((1u << T) - 1u) : 0u;
        for (uint32_t t = 0u; t < T; ++t)
            if (f32_to_bits(x[size_t(t) * K + k]) != 0u) mask |= 1u << t;
        if (mask != 0u) out.push_back(active_entry(k, mask));
    }
    return out;
}

// Dense Split-K partials in layout [s][t][n].
template <uint32_t T, uint32_t S>
inline void reference_dense_partials(U16 col, F32 x, uint32_t N, uint32_t K,
                                     float* partial) {
    static_assert(T >= 1u && T <= 4u, "T");
    static_assert(S >= 1u && (S & (S - 1u)) == 0u, "S");
    shape_check(N, K, col.size());
    input_check(x, K, T);
    require(valid_splits(K, S), "Split-K shape");
    require(partial != nullptr, "partial buffer");
    const uint32_t len = split_len(K, S);
    for (uint32_t s = 0u; s < S; ++s) {
        const uint32_t k0 = split_begin(K, S, s);
        const uint32_t k1 = k0 + len;
        for (uint32_t tile = 0u; tile < N / kWaveRows; ++tile) {
            const uint32_t row0 = tile * kWaveRows;
            for (uint32_t t = 0u; t < T; ++t) {
                float acc[kWaveRows];
                for (uint32_t r = 0u; r < kWaveRows; ++r) acc[r] = 0.0f;
                for (uint32_t k = k0; k < k1; ++k) {
                    const float xv = x[size_t(t) * K + k];
                    const uint16_t* wr = col.data() + size_t(k) * N + row0;
                    for (uint32_t r = 0u; r < kWaveRows; ++r)
                        acc[r] = w2v2_fma(expand_bf16(wr[r]), xv, acc[r]);
                }
                float* out = partial + (size_t(s) * T + t) * N + row0;
                for (uint32_t r = 0u; r < kWaveRows; ++r) out[r] = acc[r];
            }
        }
    }
}

// Gated Split-K partials in layout [s][t][n]. Mirrors the GPU kernel exactly:
// each 8-row lane group processes active entries ascending, processes all T
// tokens branchlessly (inactive token x is +0.0), and densely replays the
// whole lane group over the split when any gated accumulator is -0.0 or NaN.
template <uint32_t T, uint32_t S>
inline void reference_gated_partials(U16 col, F32 x, U32 force, U32 list,
                                     uint32_t N, uint32_t K, float* partial) {
    static_assert(T >= 1u && T <= 4u, "T");
    static_assert(S >= 1u && (S & (S - 1u)) == 0u, "S");
    shape_check(N, K, col.size());
    input_check(x, K, T);
    force_check(force, K);
    require(valid_splits(K, S), "Split-K shape");
    require(partial != nullptr, "partial buffer");
    const std::vector<uint32_t> expected = build_active_list_host(x, K, T, force);
    require(list.size() == expected.size() &&
                std::equal(list.begin(), list.end(), expected.begin()),
            "active list mismatch");
    const uint32_t len = split_len(K, S);
    for (uint32_t s = 0u; s < S; ++s) {
        const uint32_t k0 = split_begin(K, S, s);
        const uint32_t k1 = k0 + len;
        const auto first = std::lower_bound(
            list.begin(), list.end(), k0,
            [](uint32_t e, uint32_t key) { return entry_k(e) < key; });
        const auto last = std::lower_bound(
            list.begin(), list.end(), k1,
            [](uint32_t e, uint32_t key) { return entry_k(e) < key; });
        for (uint32_t tile = 0u; tile < N / kWaveRows; ++tile) {
            for (uint32_t lane = 0u; lane < kLanes; ++lane) {
                const uint32_t row0 = tile * kWaveRows + lane * kRowsPerLane;
                float acc[T][kRowsPerLane];
                for (uint32_t t = 0u; t < T; ++t)
                    for (uint32_t r = 0u; r < kRowsPerLane; ++r)
                        acc[t][r] = 0.0f;
                for (auto it = first; it != last; ++it) {
                    const uint32_t k = entry_k(*it);
                    const uint16_t* wr = col.data() + size_t(k) * N + row0;
                    for (uint32_t t = 0u; t < T; ++t) {
                        const float xv = x[size_t(t) * K + k];
                        for (uint32_t r = 0u; r < kRowsPerLane; ++r)
                            acc[t][r] =
                                w2v2_fma(expand_bf16(wr[r]), xv, acc[t][r]);
                    }
                }
                bool replay = false;
                for (uint32_t t = 0u; t < T; ++t)
                    for (uint32_t r = 0u; r < kRowsPerLane; ++r)
                        replay |= needs_dense_replay_f32(acc[t][r]);
                if (replay) {
                    for (uint32_t t = 0u; t < T; ++t)
                        for (uint32_t r = 0u; r < kRowsPerLane; ++r)
                            acc[t][r] = 0.0f;
                    for (uint32_t k = k0; k < k1; ++k) {
                        const uint16_t* wr =
                            col.data() + size_t(k) * N + row0;
                        for (uint32_t t = 0u; t < T; ++t) {
                            const float xv = x[size_t(t) * K + k];
                            for (uint32_t r = 0u; r < kRowsPerLane; ++r)
                                acc[t][r] = w2v2_fma(expand_bf16(wr[r]), xv,
                                                     acc[t][r]);
                        }
                    }
                }
                for (uint32_t t = 0u; t < T; ++t) {
                    float* out = partial + (size_t(s) * T + t) * N + row0;
                    for (uint32_t r = 0u; r < kRowsPerLane; ++r)
                        out[r] = acc[t][r];
                }
            }
        }
    }
}

// Exact fixed Split-K tree reduction of partials [s][t][n] into y [t][n].
template <uint32_t T, uint32_t S>
inline void reference_reduce_partials(const float* partial, uint32_t N,
                                      float* y) {
    static_assert(T >= 1u && T <= 4u, "T");
    static_assert(S >= 1u && (S & (S - 1u)) == 0u, "S");
    require(partial != nullptr && y != nullptr, "reduce buffers");
    require(valid_n(N), "reduce N");
    const size_t stride = static_cast<size_t>(T) * N;
    for (uint32_t t = 0u; t < T; ++t)
        for (uint32_t n = 0u; n < N; ++n)
            y[size_t(t) * N + n] =
                splitk_reduce_tree<S>(partial + size_t(t) * N + n, stride);
}

template <uint32_t T, uint32_t S>
inline std::vector<float> reference_dense(U16 col, F32 x, uint32_t N,
                                          uint32_t K) {
    std::vector<float> partial(static_cast<size_t>(S) * T * N);
    reference_dense_partials<T, S>(col, x, N, K, partial.data());
    std::vector<float> y(static_cast<size_t>(T) * N);
    reference_reduce_partials<T, S>(partial.data(), N, y.data());
    return y;
}

template <uint32_t T, uint32_t S>
inline std::vector<float> reference_gated_with_list(U16 col, F32 x, U32 force,
                                                    U32 list, uint32_t N,
                                                    uint32_t K) {
    std::vector<float> partial(static_cast<size_t>(S) * T * N);
    reference_gated_partials<T, S>(col, x, force, list, N, K, partial.data());
    std::vector<float> y(static_cast<size_t>(T) * N);
    reference_reduce_partials<T, S>(partial.data(), N, y.data());
    return y;
}

template <uint32_t T, uint32_t S>
inline std::vector<float> reference_gated(U16 col, F32 x, U32 force,
                                          uint32_t N, uint32_t K) {
    const std::vector<uint32_t> list =
        build_active_list_host(x, K, T, force);
    return reference_gated_with_list<T, S>(
        col, x, force, U32(list.data(), list.size()), N, K);
}

inline bool equal_bits(F32 a, F32 b) {
    return a.size() == b.size() &&
           std::equal(a.begin(), a.end(), b.begin(),
                      [](float x, float y) {
                          return f32_to_bits(x) == f32_to_bits(y);
                      });
}
inline uint32_t bit_diff_count(F32 a, F32 b) {
    if (a.size() != b.size()) return 0xFFFFFFFFu;
    uint32_t diffs = 0u;
    for (size_t i = 0; i < a.size(); ++i)
        if (f32_to_bits(a[i]) != f32_to_bits(b[i])) ++diffs;
    return diffs;
}
}  // namespace w2v2
#undef W2V2_HD
