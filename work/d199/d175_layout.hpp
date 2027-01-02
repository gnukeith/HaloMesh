#pragma once
// D175 L256-B32 single-copy native shared-expert BF16 W2 microkernel contract.
// Payload is an exact N*K*2 byte permutation of row-major W[n,k] BF16.
// One copy serves forced-dense blocks and union-mask sparse blocks.

#if defined(__FAST_MATH__)
#error "D175 requires strict IEEE float semantics"
#endif
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

#if defined(__HIPCC__) || defined(__HIP__) || defined(__HIP_DEVICE_COMPILE__)
#define D175_HD __host__ __device__ __forceinline__
#else
#define D175_HD inline
#endif

namespace d175 {

// ---- pinned production geometry / layout constants ------------------------
inline constexpr uint32_t kD = 5632u;                 // hidden / W2 rows N
inline constexpr uint32_t kSharedK = 7168u;           // expert_hidden_dim * 1
inline constexpr uint32_t kDenseK = 22528u;           // hidden_dim
inline constexpr uint32_t kTpRanks = 3u;
inline constexpr uint32_t kSharedShardK[3] = {2432u, 2432u, 2304u};
inline constexpr uint32_t kDenseShardK[3] = {7552u, 7552u, 7424u};
inline constexpr uint32_t kSharedLayers = 36u;
inline constexpr uint32_t kDenseLayers = 4u;
inline constexpr uint32_t kResidualStreams = 3u;
inline constexpr float kClampScale = 16.0f;
inline constexpr float kMaxForget = 0.1f;

inline constexpr uint32_t kBlockNeurons = 32u;
inline constexpr uint32_t kStripeRows = 256u;
inline constexpr uint32_t kLanes = 32u;
inline constexpr uint32_t kRowsPerLane = 8u;
inline constexpr uint32_t kChunkBytes = kStripeRows * 2u;      // 512 B
inline constexpr uint32_t kTileBytes = kBlockNeurons * kChunkBytes; // 16384 B
inline constexpr uint32_t kMaxTokens = 8u;
inline constexpr uint32_t kMaxSplits = 16u;

inline constexpr uint32_t kMetaHeaderBytes = 64u;
inline constexpr uint32_t kMagic = 0x35373144u; // "D175" little-endian
inline constexpr uint16_t kVersion = 1u;
inline constexpr uint16_t kFormatBf16W2 = 1u;
inline constexpr uint32_t kMaxDim = 65536u;

// ---- status / mutation bits ----------------------------------------------
inline constexpr uint32_t kErrNone = 0u;
inline constexpr uint32_t kErrShape = 1u << 0;
inline constexpr uint32_t kErrSplit = 1u << 1;
inline constexpr uint32_t kErrAlign = 1u << 2;
inline constexpr uint32_t kErrMeta = 1u << 3;
inline constexpr uint32_t kErrCap = 1u << 4;
inline constexpr uint32_t kErrForce = 1u << 5;
inline constexpr uint32_t kErrThreshold = 1u << 6;
inline constexpr uint32_t kErrPtr = 1u << 7;
inline constexpr uint32_t kErrRange = 1u << 8;

inline constexpr uint32_t kMutIgnoreForce = 1u << 0;
inline constexpr uint32_t kMutNegZeroAsZero = 1u << 1;
inline constexpr uint32_t kMutDropActive = 1u << 2;
inline constexpr uint32_t kMutNoReplay = 1u << 3;
inline constexpr uint32_t kMutSeqSplit = 1u << 4;
inline constexpr uint32_t kMutRankRotate = 1u << 5;
inline constexpr uint32_t kMutRankBf16 = 1u << 6;
inline constexpr uint32_t kMutNoFma = 1u << 7;
inline constexpr uint32_t kMutNoDenseSwitch = 1u << 8;

// ---- scalar bit helpers ----------------------------------------------------
D175_HD constexpr uint32_t ceil_div_u32(uint32_t n, uint32_t d) {
    return d == 0u ? 0u : (n == 0u ? 0u : 1u + (n - 1u) / d);
}
D175_HD bool is_pow2(uint32_t x) { return x != 0u && (x & (x - 1u)) == 0u; }
D175_HD bool ptr_aligned(const void* p, uintptr_t a) {
    return p != nullptr && a != 0u && ((reinterpret_cast<uintptr_t>(p) & (a - 1u)) == 0u);
}
D175_HD uint32_t f32_bits(float x) { return __builtin_bit_cast(uint32_t, x); }
D175_HD float bits_f32(uint32_t u) { return __builtin_bit_cast(float, u); }
D175_HD bool is_nan_bits(uint32_t u) {
    return (u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u;
}
D175_HD bool is_inf_bits(uint32_t u) {
    return (u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) == 0u;
}
D175_HD bool is_neg_zero_bits(uint32_t u) { return u == 0x80000000u; }
D175_HD bool is_pos_zero_bits(uint32_t u) { return u == 0x00000000u; }
D175_HD bool is_nonfinite_bf16(uint16_t w) { return (w & 0x7F80u) == 0x7F80u; }
D175_HD float expand_bf16(uint16_t w) { return bits_f32(uint32_t(w) << 16u); }

// Deterministic host/device NaN: any NaN result is +qNaN 0x7fc00000.
D175_HD float canon_nan_f32() { return bits_f32(0x7FC00000u); }
D175_HD float f32_mul(float a, float b) {
#if defined(__HIP_DEVICE_COMPILE__)
    const float r = __fmul_rn(a, b);
#else
    const float r = a * b;
#endif
    return is_nan_bits(f32_bits(r)) ? canon_nan_f32() : r;
}
D175_HD float f32_add(float a, float b) {
#if defined(__HIP_DEVICE_COMPILE__)
    const float r = __fadd_rn(a, b);
#else
    const float r = a + b;
#endif
    return is_nan_bits(f32_bits(r)) ? canon_nan_f32() : r;
}
D175_HD float f32_fma(float a, float b, float c) {
#if defined(__HIP_DEVICE_COMPILE__)
    const float r = __fmaf_rn(a, b, c);
#else
    const float r = std::fma(a, b, c);
#endif
    return is_nan_bits(f32_bits(r)) ? canon_nan_f32() : r;
}
D175_HD float f32_div(float a, float b) {
#if defined(__HIP_DEVICE_COMPILE__)
    const float r = __fdiv_rn(a, b);
#else
    const uint32_t ab = f32_bits(a), bb = f32_bits(b);
    if (is_nan_bits(ab) || is_nan_bits(bb)) return canon_nan_f32();
    if (bb == 0u) {
        if ((ab & 0x7FFFFFFFu) == 0u) return canon_nan_f32();
        const uint32_t sign = ((ab ^ bb) >> 31) << 31;
        return bits_f32(sign | 0x7F800000u);
    }
    const float r = static_cast<float>(static_cast<double>(a) / static_cast<double>(b));
    return is_nan_bits(f32_bits(r)) ? canon_nan_f32() : r;
#endif
}
// RNE binary32 -> BF16 bits; NaN canonical +0x7fc0; preserves zero sign.
D175_HD uint16_t bf16_from_f32_rne(float x) {
    const uint32_t u = f32_bits(x);
    const uint32_t exp = (u >> 23) & 0xFFu;
    const uint32_t frac = u & 0x7FFFFFu;
    if (exp == 0xFFu) return frac ? uint16_t(0x7FC0u) : uint16_t(u >> 16);
    const uint32_t lsb = (u >> 16) & 1u;
    const uint32_t rounded = (u + 0x7FFFu + lsb) >> 16;
    return uint16_t(rounded & 0xFFFFu);
}

// Host dense/shared activation: official-mlp `_clamped_relu2_kernel`.
// tanh lowering is host glibc binary64->f32 convention (backend unresolved).
inline float tanh_host_f32(float x) {
    const uint32_t u = f32_bits(x);
    if (is_nan_bits(u)) return canon_nan_f32();
    if (is_inf_bits(u)) return (u >> 31) ? -1.0f : 1.0f;
    if ((u & 0x7FFFFFFFu) == 0u) return x;
    return static_cast<float>(std::tanh(static_cast<double>(x)));
}
inline uint16_t dense_activation_bf16(uint16_t y_bf16, bool mutation_no_clamp = false,
                                      bool mutation_naive_fmax = false) {
    const float y = expand_bf16(y_bf16);
    if (mutation_no_clamp) {
        const uint32_t ub = f32_bits(y);
        if (is_nan_bits(ub)) return mutation_naive_fmax ? uint16_t(0x0000u) : uint16_t(0x7FC0u);
        const float r = y > 0.0f ? y : 0.0f;
        return bf16_from_f32_rne(f32_mul(r, r));
    }
    const float x = f32_mul(y, 0.0625f);
    const float t = tanh_host_f32(x);
    const float c = f32_mul(16.0f, t);
    const uint32_t cb = f32_bits(c);
    const float r = is_nan_bits(cb) ? (mutation_naive_fmax ? 0.0f : canon_nan_f32())
                                    : (c > 0.0f ? c : 0.0f);
    if (mutation_naive_fmax && is_nan_bits(cb)) return uint16_t(0x0000u);
    return bf16_from_f32_rne(f32_mul(r, r));
}

// Host sigmoid convention (FP64 libm exp -> f32 add/div), pinned control.
inline float sigmoid_host_f32(float x) {
    const uint32_t u = f32_bits(x);
    if (is_nan_bits(u)) return canon_nan_f32();
    if (is_inf_bits(u)) return (u >> 31) ? 0.0f : 1.0f;
    const float neg = bits_f32(u ^ 0x80000000u);
    const float e = static_cast<float>(std::exp(static_cast<double>(neg)));
    return f32_div(1.0f, f32_add(1.0f, e));
}

// ---- header/meta serialization -------------------------------------------
D175_HD uint16_t get_u16_le(const uint8_t* p) {
    return uint16_t(uint32_t(p[0]) | (uint32_t(p[1]) << 8u));
}
D175_HD uint32_t get_u32_le(const uint8_t* p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8u) | (uint32_t(p[2]) << 16u) |
           (uint32_t(p[3]) << 24u);
}
D175_HD uint64_t get_u64_le(const uint8_t* p) {
    return uint64_t(get_u32_le(p)) | (uint64_t(get_u32_le(p + 4u)) << 32u);
}
D175_HD void put_u16_le(uint8_t* p, uint16_t v) {
    p[0] = uint8_t(v & 0xFFu);
    p[1] = uint8_t((v >> 8u) & 0xFFu);
}
D175_HD void put_u32_le(uint8_t* p, uint32_t v) {
    p[0] = uint8_t(v & 0xFFu);
    p[1] = uint8_t((v >> 8u) & 0xFFu);
    p[2] = uint8_t((v >> 16u) & 0xFFu);
    p[3] = uint8_t((v >> 24u) & 0xFFu);
}
D175_HD void put_u64_le(uint8_t* p, uint64_t v) {
    put_u32_le(p, uint32_t(v & 0xFFFFFFFFu));
    put_u32_le(p + 4u, uint32_t(v >> 32u));
}

D175_HD uint32_t blocks_for_k(uint32_t K) { return ceil_div_u32(K, kBlockNeurons); }
D175_HD uint32_t force_words_for_k(uint32_t K) { return blocks_for_k(K); }
D175_HD uint32_t block_neurons(uint32_t K, uint32_t b) {
    const uint32_t remain = K - b * kBlockNeurons;
    return remain < kBlockNeurons ? remain : kBlockNeurons;
}
D175_HD uint64_t payload_bytes_for(uint32_t N, uint32_t K) {
    return uint64_t(N) * uint64_t(K) * 2u;
}
D175_HD uint64_t meta_bytes_for(uint32_t K) {
    return uint64_t(kMetaHeaderBytes) + 4u * uint64_t(force_words_for_k(K));
}
D175_HD uint32_t stripes_for_n(uint32_t N) { return ceil_div_u32(N, kStripeRows); }
D175_HD uint32_t stripe_rows(uint32_t N, uint32_t s) {
    const uint32_t used = s * kStripeRows;
    const uint32_t remain = N - used;
    return remain < kStripeRows ? remain : kStripeRows;
}
D175_HD uint64_t stripe_base(uint32_t K, uint32_t s) {
    return uint64_t(s) * uint64_t(K) * uint64_t(kChunkBytes);
}
D175_HD uint64_t block_offset(uint32_t N, uint32_t K, uint32_t s, uint32_t b) {
    const uint32_t rows = stripe_rows(N, s);
    return stripe_base(K, s) + uint64_t(b) * uint64_t(kBlockNeurons) * uint64_t(rows) * 2u;
}
D175_HD uint64_t chunk_offset(uint32_t N, uint32_t K, uint32_t k, uint32_t s) {
    const uint32_t rows = stripe_rows(N, s);
    const uint32_t b = k / kBlockNeurons;
    const uint32_t j = k % kBlockNeurons;
    return block_offset(N, K, s, b) + uint64_t(j) * uint64_t(rows) * 2u;
}
D175_HD uint64_t bf16_offset(uint32_t N, uint32_t K, uint32_t k, uint32_t n) {
    const uint32_t s = n / kStripeRows;
    const uint32_t r = n % kStripeRows;
    return chunk_offset(N, K, k, s) + uint64_t(r) * 2u;
}
D175_HD uint16_t bf16_at(const uint8_t* payload, uint32_t N, uint32_t K, uint32_t k,
                         uint32_t n) {
    return get_u16_le(payload + bf16_offset(N, K, k, n));
}

struct RankMeta {
    uint32_t N = 0, K = 0, K_global = 0, k0 = 0, rank = 0, ranks = 0;
    uint64_t payload_bytes = 0, meta_bytes = 0;
    uint32_t force_words = 0;
};

D175_HD bool valid_meta_shape(uint32_t N, uint32_t K, uint32_t K_global, uint32_t k0,
                              uint32_t rank, uint32_t ranks) {
    return N != 0u && K != 0u && N <= kMaxDim && K <= kMaxDim &&
           K_global >= K && k0 <= K_global - K && ranks != 0u && rank < ranks &&
           K_global <= kMaxDim && uint64_t(k0) + K <= K_global;
}

inline uint32_t write_rank_meta(uint8_t* meta, size_t meta_cap, uint32_t N, uint32_t K,
                                uint32_t K_global, uint32_t k0, uint32_t rank,
                                uint32_t ranks, const uint32_t* force_words) {
    if (!valid_meta_shape(N, K, K_global, k0, rank, ranks) || force_words == nullptr)
        return kErrShape;
    if (meta == nullptr || meta_cap < meta_bytes_for(K)) return kErrCap;
    const uint32_t W = force_words_for_k(K);
    const uint32_t kb = block_neurons(K, W - 1u);
    const uint32_t tail_mask = kb == 32u ? 0xFFFFFFFFu : ((1u << kb) - 1u);
    if ((force_words[W - 1u] & ~tail_mask) != 0u) return kErrForce;
    std::memset(meta, 0, kMetaHeaderBytes);
    put_u32_le(meta + 0, kMagic);
    put_u16_le(meta + 4, kVersion);
    put_u16_le(meta + 6, kFormatBf16W2);
    put_u32_le(meta + 8, N);
    put_u32_le(meta + 12, K);
    put_u32_le(meta + 16, K_global);
    put_u32_le(meta + 20, k0);
    put_u32_le(meta + 24, rank);
    put_u32_le(meta + 28, ranks);
    put_u64_le(meta + 32, payload_bytes_for(N, K));
    put_u64_le(meta + 40, meta_bytes_for(K));
    put_u32_le(meta + 48, W);
    put_u16_le(meta + 52, uint16_t(kStripeRows));
    put_u16_le(meta + 54, uint16_t(kBlockNeurons));
    put_u32_le(meta + 56, 0u);
    put_u32_le(meta + 60, 0u);
    for (uint32_t w = 0u; w < W; ++w)
        put_u32_le(meta + kMetaHeaderBytes + 4u * w, force_words[w]);
    return kErrNone;
}

inline uint32_t parse_rank_meta(const uint8_t* meta, size_t meta_cap, RankMeta& out) {
    if (meta == nullptr) return kErrPtr;
    if (meta_cap < kMetaHeaderBytes) return kErrCap;
    if (get_u32_le(meta + 0) != kMagic) return kErrMeta;
    if (get_u16_le(meta + 4) != kVersion || get_u16_le(meta + 6) != kFormatBf16W2)
        return kErrMeta;
    out.N = get_u32_le(meta + 8);
    out.K = get_u32_le(meta + 12);
    out.K_global = get_u32_le(meta + 16);
    out.k0 = get_u32_le(meta + 20);
    out.rank = get_u32_le(meta + 24);
    out.ranks = get_u32_le(meta + 28);
    out.payload_bytes = get_u64_le(meta + 32);
    out.meta_bytes = get_u64_le(meta + 40);
    out.force_words = get_u32_le(meta + 48);
    const uint32_t stripe = get_u16_le(meta + 52);
    const uint32_t blockn = get_u16_le(meta + 54);
    const uint32_t r0 = get_u32_le(meta + 56);
    const uint32_t r1 = get_u32_le(meta + 60);
    if (!valid_meta_shape(out.N, out.K, out.K_global, out.k0, out.rank, out.ranks))
        return kErrShape;
    const uint32_t W = force_words_for_k(out.K);
    if (out.force_words != W || stripe != kStripeRows || blockn != kBlockNeurons ||
        r0 != 0u || r1 != 0u)
        return kErrMeta;
    if (out.payload_bytes != payload_bytes_for(out.N, out.K) ||
        out.meta_bytes != meta_bytes_for(out.K))
        return kErrMeta;
    if (meta_cap < out.meta_bytes) return kErrCap;
    const uint32_t kb = block_neurons(out.K, W - 1u);
    const uint32_t tail_mask = kb == 32u ? 0xFFFFFFFFu : ((1u << kb) - 1u);
    const uint32_t last = get_u32_le(meta + kMetaHeaderBytes + 4u * (W - 1u));
    if ((last & ~tail_mask) != 0u) return kErrForce;
    return kErrNone;
}
D175_HD uint32_t force_word_at(const uint8_t* meta, uint32_t w) {
    return get_u32_le(meta + kMetaHeaderBytes + 4u * w);
}

// Cross-rank coherence is validated after RankView/bind definitions.

struct RankView {
    const uint8_t* payload = nullptr;
    const uint8_t* meta = nullptr;
    size_t payload_cap = 0, meta_cap = 0;
    RankMeta info{};
};
inline uint32_t bind_rank(RankView& v, const uint8_t* payload, size_t payload_cap,
                          const uint8_t* meta, size_t meta_cap) {
    if (payload == nullptr || meta == nullptr) return kErrPtr;
    if (!ptr_aligned(payload, 16u) || !ptr_aligned(meta, 4u)) return kErrAlign;
    RankMeta info;
    const uint32_t e = parse_rank_meta(meta, meta_cap, info);
    if (e != kErrNone) return e;
    if (payload_cap < info.payload_bytes) return kErrCap;
    v.payload = payload;
    v.meta = meta;
    v.payload_cap = payload_cap;
    v.meta_cap = meta_cap;
    v.info = info;
    return kErrNone;
}

// Ranks 0..R-1 unique, N/K_global equal, local k ranges form an exact
// gap-free partition of [0,K_global).
inline uint32_t validate_rank_set(const std::vector<RankView>& views) {
    if (views.empty()) return kErrMeta;
    const uint32_t R = uint32_t(views.size());
    if (R > kMaxDim) return kErrMeta;
    const uint32_t N = views[0].info.N;
    const uint32_t Kg = views[0].info.K_global;
    std::vector<uint8_t> seen(R, 0u);
    std::vector<std::pair<uint32_t, uint32_t>> spans(R, {0u, 0u});
    for (const auto& v : views) {
        if (v.payload == nullptr || v.meta == nullptr) return kErrPtr;
        const auto& m = v.info;
        if (m.ranks != R || m.N != N || m.K_global != Kg || m.rank >= R) return kErrMeta;
        if (seen[m.rank]) return kErrMeta;
        seen[m.rank] = 1u;
        spans[m.rank] = {m.k0, m.K};
        if (uint64_t(m.k0) + m.K > Kg) return kErrMeta;
    }
    uint32_t off = 0u;
    for (uint32_t r = 0u; r < R; ++r) {
        if (!seen[r] || spans[r].first != off || spans[r].second == 0u) return kErrMeta;
        off += spans[r].second;
    }
    return off == Kg ? kErrNone : kErrMeta;
}

// ---- canonical <-> L256-B32 conversion ------------------------------------
struct PackedRank {
    uint32_t N = 0, K = 0, K_global = 0, k0 = 0, rank = 0, ranks = 0;
    std::vector<uint8_t> payload;
    std::vector<uint8_t> meta;
};

struct SharedShards {
    uint32_t N = 0, K_global = 0;
    std::vector<uint32_t> k0, klen;
};

inline SharedShards make_shards(uint32_t N, const std::vector<uint32_t>& lens,
                                uint32_t K_global = 0u) {
    SharedShards s;
    s.N = N;
    uint64_t sum = 0u;
    for (uint32_t k : lens) sum += k;
    if (K_global == 0u) K_global = uint32_t(sum);
    s.K_global = K_global;
    uint32_t off = 0u;
    for (uint32_t k : lens) {
        s.k0.push_back(off);
        s.klen.push_back(k);
        off += k;
    }
    return s;
}
inline const SharedShards& shared_shards_prod() {
    static const SharedShards s = make_shards(kD, {kSharedShardK[0], kSharedShardK[1],
                                                   kSharedShardK[2]});
    return s;
}
inline const SharedShards& dense_shards_prod() {
    static const SharedShards s = make_shards(kD, {kDenseShardK[0], kDenseShardK[1],
                                                   kDenseShardK[2]});
    return s;
}

// Pack canonical global row-major W[N, K_global] BF16 bits into all rank shards.
inline std::vector<PackedRank> pack_shared_w2(const uint16_t* global_w,
                                              const SharedShards& sh) {
    if (global_w == nullptr || sh.k0.size() != sh.klen.size() ||
        sh.k0.empty() || sh.k0.size() > kMaxDim)
        throw std::invalid_argument("pack shape/ptr");
    uint32_t off = 0u;
    for (size_t r = 0u; r < sh.k0.size(); ++r) {
        if (sh.k0[r] != off || sh.klen[r] == 0u) throw std::invalid_argument("shard prefix");
        off += sh.klen[r];
    }
    if (off != sh.K_global || sh.K_global == 0u || sh.N == 0u ||
        sh.N > kMaxDim || sh.K_global > kMaxDim)
        throw std::invalid_argument("shard total");
    std::vector<PackedRank> out(sh.k0.size());
    for (size_t rr = 0u; rr < sh.k0.size(); ++rr) {
        PackedRank& p = out[rr];
        p.N = sh.N;
        p.K = sh.klen[rr];
        p.K_global = sh.K_global;
        p.k0 = sh.k0[rr];
        p.rank = uint32_t(rr);
        p.ranks = uint32_t(sh.k0.size());
        p.payload.assign(size_t(payload_bytes_for(p.N, p.K)), 0u);
        p.meta.assign(size_t(meta_bytes_for(p.K)), 0u);
        std::vector<uint32_t> force(force_words_for_k(p.K), 0u);
        uint8_t* pay = p.payload.data();
        for (uint32_t n = 0u; n < p.N; ++n) {
            for (uint32_t k = 0u; k < p.K; ++k) {
                const uint16_t w = global_w[size_t(n) * sh.K_global + sh.k0[rr] + k];
                put_u16_le(pay + bf16_offset(p.N, p.K, k, n), w);
                if (is_nonfinite_bf16(w))
                    force[k >> 5u] |= 1u << (k & 31u);
            }
        }
        const uint32_t e = write_rank_meta(p.meta.data(), p.meta.size(), p.N, p.K,
                                           p.K_global, p.k0, p.rank, p.ranks,
                                           force.data());
        if (e != kErrNone) throw std::invalid_argument("meta write");
    }
    return out;
}

inline std::vector<uint16_t> unpack_rank_w2(const PackedRank& p) {
    RankView v;
    if (bind_rank(v, p.payload.data(), p.payload.size(), p.meta.data(), p.meta.size()) != kErrNone)
        throw std::invalid_argument("unpack bind");
    std::vector<uint16_t> row(size_t(p.N) * p.K);
    for (uint32_t n = 0u; n < p.N; ++n)
        for (uint32_t k = 0u; k < p.K; ++k)
            row[size_t(n) * p.K + k] = bf16_at(v.payload, p.N, p.K, k, n);
    return row;
}

inline std::vector<uint16_t> unpack_shared_w2(const std::vector<PackedRank>& ranks) {
    if (ranks.empty()) throw std::invalid_argument("empty ranks");
    const uint32_t N = ranks[0].N, Kg = ranks[0].K_global;
    uint32_t off = 0u;
    for (size_t r = 0u; r < ranks.size(); ++r) {
        if (ranks[r].N != N || ranks[r].K_global != Kg || ranks[r].k0 != off)
            throw std::invalid_argument("unpack shards");
        off += ranks[r].K;
    }
    if (off != Kg) throw std::invalid_argument("unpack total");
    std::vector<uint16_t> global(size_t(N) * Kg);
    for (const auto& p : ranks) {
        const auto row = unpack_rank_w2(p);
        for (uint32_t n = 0u; n < N; ++n)
            for (uint32_t k = 0u; k < p.K; ++k)
                global[size_t(n) * Kg + p.k0 + k] = row[size_t(n) * p.K + k];
    }
    return global;
}

// ---- runtime union mask builder --------------------------------------------
struct MaskPlan {
    uint32_t T = 0, K = 0, W = 0;
    std::vector<uint32_t> uni;     // [W]
    std::vector<uint8_t> counts;   // popcount(uni[w])
    std::vector<uint8_t> modes;    // 0 skip, 1 sparse, 2 dense
};

inline uint32_t build_union_masks(const RankView& v, const uint16_t* mid_bf16, uint32_t T,
                                  uint32_t threshold, MaskPlan& plan, uint32_t mut = 0u) {
    if (v.payload == nullptr || v.meta == nullptr) return kErrPtr;
    if (T == 0u || T > kMaxTokens || threshold == 0u || threshold > 33u)
        return kErrThreshold;
    if (mid_bf16 == nullptr) return kErrPtr;
    const uint32_t K = v.info.K;
    const uint32_t W = force_words_for_k(K);
    plan = MaskPlan{};
    plan.T = T;
    plan.K = K;
    plan.W = W;
    plan.uni.assign(W, 0u);
    plan.counts.assign(W, 0u);
    plan.modes.assign(W, 0u);
    for (uint32_t w = 0u; w < W; ++w) {
        const uint32_t kb = block_neurons(K, w);
        const uint32_t valid = kb == 32u ? 0xFFFFFFFFu : ((1u << kb) - 1u);
        uint32_t u = (mut & kMutIgnoreForce) ? 0u : force_word_at(v.meta, w);
        for (uint32_t j = 0u; j < kb; ++j) {
            const uint32_t k = w * kBlockNeurons + j;
            bool live = false;
            for (uint32_t t = 0u; t < T; ++t) {
                const uint16_t bits = mid_bf16[size_t(t) * K + k];
                if ((mut & kMutNegZeroAsZero) ? ((bits & 0x7FFFu) != 0u)
                                              : bits != 0x0000u)
                    live = true;
            }
            if (live) u |= 1u << j;
        }
        u &= valid;
        plan.uni[w] = u;
    }
    if ((mut & kMutDropActive) != 0u) {
        for (uint32_t w = 0u; w < W; ++w) {
            if (plan.uni[w] != 0u) {
                plan.uni[w] &= plan.uni[w] - 1u;
                break;
            }
        }
    }
    for (uint32_t w = 0u; w < W; ++w) {
        const uint32_t kb = block_neurons(K, w);
        const uint32_t cnt = uint32_t(__builtin_popcount(plan.uni[w]));
        const uint32_t need = threshold < kb ? threshold : kb;
        plan.counts[w] = uint8_t(cnt);
        const bool no_dense = (mut & kMutNoDenseSwitch) != 0u;
        plan.modes[w] = cnt == 0u ? 0u : ((!no_dense && cnt >= need) ? 2u : 1u);
    }
    return kErrNone;
}

// ---- split ranges / reduction ---------------------------------------------
D175_HD void split_block_range(uint32_t K, uint32_t S, uint32_t s, uint32_t& b0,
                               uint32_t& b1) {
    const uint32_t B = blocks_for_k(K);
    const uint32_t q = B / S;
    const uint32_t rem = B % S;
    b0 = s * q + (s < rem ? s : rem);
    b1 = b0 + q + (s < rem ? 1u : 0u);
}
D175_HD uint32_t split_k_begin(uint32_t K, uint32_t S, uint32_t s) {
    uint32_t b0, b1;
    split_block_range(K, S, s, b0, b1);
    const uint32_t k0 = b0 * kBlockNeurons;
    return k0 > K ? K : k0;
}
D175_HD uint32_t split_k_end(uint32_t K, uint32_t S, uint32_t s) {
    uint32_t b0, b1;
    split_block_range(K, S, s, b0, b1);
    const uint32_t k1 = b1 * kBlockNeurons;
    return k1 > K ? K : k1;
}

struct ComputeStats {
    uint64_t dense_blocks = 0, sparse_blocks = 0, skipped_blocks = 0;
    uint64_t dense_lane_chunks = 0, sparse_lane_chunks = 0;
    uint64_t skipped_lane_chunks = 0, replay_lane_chunks = 0;
    uint64_t replay_lanes = 0;
    uint64_t weight_useful_bytes = 0, replay_weight_bytes = 0;
    uint64_t mask_build_read_bytes = 0, mask_build_write_bytes = 0;
    uint64_t compute_mask_read_bytes = 0;
    uint64_t partial_write_bytes = 0, split_reduce_read_bytes = 0;
    uint64_t split_reduce_write_bytes = 0, rank_reduce_read_bytes = 0;
    uint64_t rank_reduce_write_bytes = 0;
    uint64_t launches = 0, dependency_boundaries = 0, cross_rank_barriers = 0;
    uint32_t active_words = 0;
    uint64_t meta_recurring_bytes() const {
        return mask_build_read_bytes + mask_build_write_bytes + compute_mask_read_bytes;
    }
};

// Actual compiled lane body: 32 lanes x 8 rows, 32-neuron blocks, k ascending.
// Returns number of lane chunks read.
template <uint32_t T>
inline uint64_t lane_kernel_body(const RankView& v, const uint16_t* mid, uint32_t sp,
                                 uint32_t b0, uint32_t b1, uint32_t stripe, uint32_t lane,
                                 bool force_dense, const MaskPlan& plan, uint32_t mut,
                                 float* partial, ComputeStats& st) {
    const uint32_t N = v.info.N, K = v.info.K;
    const uint32_t rows_stripe = stripe_rows(N, stripe);
    const uint32_t r0 = lane * kRowsPerLane;
    if (r0 >= rows_stripe) return 0u;
    const uint32_t nrows = (rows_stripe - r0) < kRowsPerLane ? (rows_stripe - r0)
                                                              : kRowsPerLane;
    const bool use_fma = (mut & kMutNoFma) == 0u;
    const bool lane_full_vec = (rows_stripe == kStripeRows);
    const uint8_t* pay = v.payload;
    float acc[T][kRowsPerLane];
    for (uint32_t t = 0u; t < T; ++t)
        for (uint32_t r = 0u; r < kRowsPerLane; ++r) acc[t][r] = 0.0f;

    uint64_t chunks = 0u;
    bool did_skip = false;
    auto apply_k = [&](uint32_t b, uint32_t j) {
        const uint32_t k = b * kBlockNeurons + j;
        const uint64_t off = chunk_offset(N, K, k, stripe);
        float w[kRowsPerLane];
        if (lane_full_vec) {
            // Full stripe: chunk = 512 B; lane l = aligned 16 B uint4 (8 BF16).
            const uint8_t* p = pay + off + uint64_t(lane) * 16u;
#if defined(__HIP_DEVICE_COMPILE__)
            const uint4 q = *reinterpret_cast<const uint4*>(p);
            const uint32_t ws[4] = {q.x, q.y, q.z, q.w};
            for (uint32_t p2 = 0u; p2 < 4u; ++p2) {
                w[p2 * 2u] = bits_f32(ws[p2] << 16u);
                w[p2 * 2u + 1u] = bits_f32(ws[p2] & 0xFFFF0000u);
            }
#else
            uint32_t ws[4];
            std::memcpy(ws, p, 16u);
            for (uint32_t p2 = 0u; p2 < 4u; ++p2) {
                w[p2 * 2u] = bits_f32(ws[p2] << 16u);
                w[p2 * 2u + 1u] = bits_f32(ws[p2] & 0xFFFF0000u);
            }
#endif
        } else {
            const uint8_t* p = pay + off + uint64_t(r0) * 2u;
            for (uint32_t r = 0u; r < kRowsPerLane; ++r)
                w[r] = r < nrows ? expand_bf16(get_u16_le(p + 2u * r)) : 0.0f;
        }
        for (uint32_t t = 0u; t < T; ++t) {
            const float xv = expand_bf16(mid[size_t(t) * K + k]);
            for (uint32_t r = 0u; r < nrows; ++r) {
                if (use_fma)
                    acc[t][r] = f32_fma(w[r], xv, acc[t][r]);
                else
                    acc[t][r] = f32_add(acc[t][r], f32_mul(w[r], xv));
            }
        }
        ++chunks;
    };
    auto run_range = [&](bool dense_all) {
        for (uint32_t b = b0; b < b1; ++b) {
            const uint32_t kb = block_neurons(K, b);
            const uint32_t valid = kb == 32u ? 0xFFFFFFFFu : ((1u << kb) - 1u);
            uint32_t mode;
            if (force_dense || dense_all)
                mode = 2u;
            else
                mode = plan.modes[b];
            if (mode == 0u) {
                did_skip = true;
                continue;
            }
            if (mode == 2u) {
                for (uint32_t j = 0u; j < kb; ++j) apply_k(b, j);
            } else {
                uint32_t bits = plan.uni[b] & valid;
                if (bits != valid) did_skip = true;
                while (bits != 0u) {
                    const uint32_t j = uint32_t(__builtin_ctz(bits));
                    bits &= bits - 1u;
                    apply_k(b, j);
                }
            }
        }
    };
    run_range(false);
    bool replay = false;
    if (!force_dense && did_skip && (mut & kMutNoReplay) == 0u) {
        for (uint32_t t = 0u; t < T; ++t)
            for (uint32_t r = 0u; r < nrows; ++r) {
                const uint32_t ub = f32_bits(acc[t][r]);
                if (is_neg_zero_bits(ub) || is_nan_bits(ub)) replay = true;
            }
    }
    if (replay) {
        const uint64_t before = chunks;
        for (uint32_t t = 0u; t < T; ++t)
            for (uint32_t r = 0u; r < kRowsPerLane; ++r) acc[t][r] = 0.0f;
        did_skip = false;
        run_range(true);
        st.replay_lane_chunks += chunks - before;
        st.replay_lanes += 1u;
        st.replay_weight_bytes += (chunks - before) * uint64_t(nrows) * 2u;
    }
    const size_t stride = size_t(T) * N;
    for (uint32_t t = 0u; t < T; ++t) {
        float* dst = partial + size_t(sp) * stride + size_t(t) * N + stripe * kStripeRows + r0;
        for (uint32_t r = 0u; r < nrows; ++r) dst[r] = acc[t][r];
    }
    st.weight_useful_bytes += chunks * uint64_t(nrows) * 2u;
    return chunks;
}

inline uint32_t compute_rank_partials_t(const RankView& v, const uint16_t* mid, uint32_t T,
                                        uint32_t S, bool force_dense, uint32_t threshold,
                                        uint32_t mut, float* partial, ComputeStats& st) {
    st = ComputeStats{};
    if (v.payload == nullptr || v.meta == nullptr) return kErrPtr;
    if (T == 0u || T > kMaxTokens) return kErrRange;
    if (!is_pow2(S) || S > kMaxSplits) return kErrSplit;
    if (threshold == 0u || threshold > 33u) return kErrThreshold;
    if (mid == nullptr || partial == nullptr) return kErrPtr;
    if (!ptr_aligned(partial, 16u)) return kErrAlign;
    const uint32_t N = v.info.N, K = v.info.K;
    MaskPlan plan;
    if (!force_dense) {
        const uint32_t e = build_union_masks(v, mid, T, threshold, plan, mut);
        if (e != kErrNone) return e;
        st.mask_build_read_bytes = uint64_t(T) * K * 2u + 4u * plan.W;
        st.mask_build_write_bytes = 4u * plan.W;
        st.compute_mask_read_bytes = 4u * plan.W;
        st.launches = 2u;
        st.dependency_boundaries = 1u;
        for (uint8_t c : plan.counts) st.active_words += c;
    } else {
        st.launches = 1u;
    }
    const uint32_t stripes = stripes_for_n(N);
    // Stats block units per stripe (all rows) for readability.
    if (!force_dense)
        for (uint32_t b = 0u; b < plan.W; ++b) {
            if (plan.modes[b] == 2u) st.dense_blocks += stripes;
            else if (plan.modes[b] == 1u) st.sparse_blocks += stripes;
            else st.skipped_blocks += stripes;
        }
    else
        st.dense_blocks = uint64_t(plan.W == 0u ? blocks_for_k(K) : blocks_for_k(K)) * stripes;
    const size_t stride = size_t(T) * N;
    (void)stride;
    for (uint32_t sp = 0u; sp < S; ++sp) {
        uint32_t b0, b1;
        split_block_range(K, S, sp, b0, b1);
        for (uint32_t sf = 0u; sf < stripes; ++sf) {
            for (uint32_t lane = 0u; lane < kLanes; ++lane) {
                uint64_t chunks = 0u;
                switch (T) {
                    case 1u: chunks = lane_kernel_body<1>(v, mid, sp, b0, b1, sf, lane,
                                                          force_dense, plan, mut, partial, st); break;
                    case 2u: chunks = lane_kernel_body<2>(v, mid, sp, b0, b1, sf, lane,
                                                          force_dense, plan, mut, partial, st); break;
                    case 3u: chunks = lane_kernel_body<3>(v, mid, sp, b0, b1, sf, lane,
                                                          force_dense, plan, mut, partial, st); break;
                    case 4u: chunks = lane_kernel_body<4>(v, mid, sp, b0, b1, sf, lane,
                                                          force_dense, plan, mut, partial, st); break;
                    case 5u: chunks = lane_kernel_body<5>(v, mid, sp, b0, b1, sf, lane,
                                                          force_dense, plan, mut, partial, st); break;
                    case 6u: chunks = lane_kernel_body<6>(v, mid, sp, b0, b1, sf, lane,
                                                          force_dense, plan, mut, partial, st); break;
                    case 7u: chunks = lane_kernel_body<7>(v, mid, sp, b0, b1, sf, lane,
                                                          force_dense, plan, mut, partial, st); break;
                    default: chunks = lane_kernel_body<8>(v, mid, sp, b0, b1, sf, lane,
                                                          force_dense, plan, mut, partial, st); break;
                }
                // classify chunk reads: replay already counted separately
                (void)chunks;
            }
        }
    }
    st.partial_write_bytes = uint64_t(S) * T * N * 4u;
    if (S > 1u) {
        st.launches += 1u;
        st.dependency_boundaries += 1u;
        st.split_reduce_read_bytes = uint64_t(S) * T * N * 4u;
        st.split_reduce_write_bytes = uint64_t(T) * N * 4u;
    }
    return kErrNone;
}

inline uint32_t compute_rank_partials(const RankView& v, const uint16_t* mid, uint32_t T,
                                      uint32_t S, bool force_dense, uint32_t threshold,
                                      uint32_t mut, float* partial, ComputeStats& st) {
    // v.info might be unbound; infer via meta parse if needed done by caller.
    return compute_rank_partials_t(v, mid, T, S, force_dense, threshold, mut, partial, st);
}

// Scalar dense reference: per split blocks, k ascending, strict FMA or mul+add.
inline void reference_rank_partials(const RankView& v, const uint16_t* mid, uint32_t T,
                                    uint32_t S, float* partial, uint32_t mut = 0u) {
    const uint32_t N = v.info.N, K = v.info.K;
    const size_t stride = size_t(T) * N;
    const bool use_fma = (mut & kMutNoFma) == 0u;
    for (uint32_t sp = 0u; sp < S; ++sp) {
        uint32_t b0, b1;
        split_block_range(K, S, sp, b0, b1);
        const uint32_t kb0 = b0 * kBlockNeurons;
        const uint32_t kb1 = std::min(K, b1 * kBlockNeurons);
        for (uint32_t t = 0u; t < T; ++t) {
            for (uint32_t n = 0u; n < N; ++n) {
                float acc = 0.0f;
                for (uint32_t k = kb0; k < kb1; ++k) {
                    const float w = expand_bf16(bf16_at(v.payload, N, K, k, n));
                    const float x = expand_bf16(mid[size_t(t) * K + k]);
                    acc = use_fma ? f32_fma(w, x, acc) : f32_add(acc, f32_mul(w, x));
                }
                partial[size_t(sp) * stride + size_t(t) * N + n] = acc;
            }
        }
    }
}

inline void reduce_splits(const float* partial, uint32_t T, uint32_t N, uint32_t S,
                          float* rank_partial, uint32_t mut = 0u) {
    const size_t stride = size_t(T) * N;
    for (uint32_t t = 0u; t < T; ++t)
        for (uint32_t n = 0u; n < N; ++n) {
            const size_t idx = size_t(t) * N + n;
            float v[kMaxSplits] = {};
            for (uint32_t s = 0u; s < S; ++s) v[s] = partial[size_t(s) * stride + idx];
            if ((mut & kMutSeqSplit) != 0u) {
                float acc = v[0];
                for (uint32_t s = 1u; s < S; ++s) acc = f32_add(acc, v[s]);
                rank_partial[idx] = acc;
            } else {
                uint32_t count = S;
                while (count > 1u) {
                    for (uint32_t i = 0u; i < count / 2u; ++i)
                        v[i] = f32_add(v[2u * i], v[2u * i + 1u]);
                    count /= 2u;
                }
                rank_partial[idx] = v[0];
            }
        }
}

inline uint32_t reduce_ranks(const std::vector<const float*>& rank_partials, uint32_t T,
                             uint32_t N, uint16_t* out_bf16, uint32_t mut = 0u) {
    if (rank_partials.empty() || out_bf16 == nullptr) return kErrPtr;
    for (const float* p : rank_partials)
        if (p == nullptr) return kErrPtr;
    const uint32_t R = uint32_t(rank_partials.size());
    const size_t count = size_t(T) * N;
    for (size_t i = 0u; i < count; ++i) {
        float first;
        if ((mut & kMutRankBf16) != 0u)
            first = expand_bf16(bf16_from_f32_rne(rank_partials[0][i]));
        else
            first = rank_partials[0][i];
        float acc = first;
        auto add_rank = [&](uint32_t r) {
            float v = rank_partials[r][i];
            if ((mut & kMutRankBf16) != 0u) v = expand_bf16(bf16_from_f32_rne(v));
            acc = f32_add(acc, v);
        };
        if ((mut & kMutRankRotate) != 0u && R >= 3u) {
            // Explicit rival order p0 + p2 + p1 ... + p{R-1} for R=3.
            add_rank(R - 1u);
            for (uint32_t r = 1u; r + 1u < R; ++r) add_rank(r);
        } else {
            for (uint32_t r = 1u; r < R; ++r) add_rank(r);
        }
        out_bf16[i] = bf16_from_f32_rne(acc);
    }
    return kErrNone;
}

// ---- join existing post-write interface ------------------------------------
struct SharedExpertRank {
    uint32_t k0 = 0, K = 0;
    std::vector<uint16_t> w1_rowmajor; // [K][D]
    PackedRank w2;
    RankView w2_view{};
};

struct SharedExpertModel {
    uint32_t D = 0, N = 0, K_global = 0;
    std::vector<SharedExpertRank> ranks;
};

inline SharedExpertModel make_shared_model(uint32_t D, uint32_t N,
                                           const std::vector<uint16_t>& global_w1,
                                           const std::vector<uint16_t>& global_w2,
                                           const SharedShards& sh) {
    if (sh.N != N || sh.K_global == 0u || global_w1.size() != size_t(sh.K_global) * D ||
        global_w2.size() != size_t(N) * sh.K_global)
        throw std::invalid_argument("shared model shape");
    SharedExpertModel m;
    m.D = D;
    m.N = N;
    m.K_global = sh.K_global;
    auto packs = pack_shared_w2(global_w2.data(), sh);
    for (size_t r = 0u; r < packs.size(); ++r) {
        SharedExpertRank rr;
        rr.k0 = sh.k0[r];
        rr.K = sh.klen[r];
        rr.w1_rowmajor.resize(size_t(rr.K) * D);
        for (uint32_t k = 0u; k < rr.K; ++k)
            for (uint32_t d = 0u; d < D; ++d)
                rr.w1_rowmajor[size_t(k) * D + d] =
                    global_w1[size_t(rr.k0 + k) * D + d];
        rr.w2 = packs[r];
        const uint32_t e = bind_rank(rr.w2_view, rr.w2.payload.data(), rr.w2.payload.size(),
                                     rr.w2.meta.data(), rr.w2.meta.size());
        if (e != kErrNone) throw std::invalid_argument("shared model bind");
        m.ranks.push_back(std::move(rr));
    }
    return m;
}

inline void w1_activation_shard(const SharedExpertRank& r, uint32_t D, const uint16_t* post_bf16,
                                uint32_t T, uint16_t* mid_bf16, bool act_no_clamp = false,
                                bool act_naive_fmax = false, bool use_fma = true) {
    for (uint32_t t = 0u; t < T; ++t) {
        const uint16_t* x = post_bf16 + size_t(t) * D;
        for (uint32_t k = 0u; k < r.K; ++k) {
            const uint16_t* row = r.w1_rowmajor.data() + size_t(k) * D;
            float acc = 0.0f;
            for (uint32_t d = 0u; d < D; ++d) {
                const float wf = expand_bf16(row[d]);
                const float xf = expand_bf16(x[d]);
                if (use_fma)
                    acc = f32_fma(wf, xf, acc);
                else
                    acc = f32_add(acc, f32_mul(wf, xf));
            }
            const uint16_t pre = bf16_from_f32_rne(acc);
            mid_bf16[size_t(t) * r.K + k] =
                dense_activation_bf16(pre, act_no_clamp, act_naive_fmax);
        }
    }
}

// Router reads the pre-write normalized shortcut, never post-write ffn_in.
inline void router_shortcut_logits(const uint16_t* shortcut_norm_bf16,
                                   const uint16_t* gate_rowmajor, uint32_t T, uint32_t E,
                                   uint32_t D, float* logits_fp32) {
    for (uint32_t t = 0u; t < T; ++t) {
        const uint16_t* x = shortcut_norm_bf16 + size_t(t) * D;
        for (uint32_t e = 0u; e < E; ++e) {
            const uint16_t* row = gate_rowmajor + size_t(e) * D;
            float acc = 0.0f;
            for (uint32_t d = 0u; d < D; ++d)
                acc = f32_fma(expand_bf16(row[d]), expand_bf16(x[d]), acc);
            logits_fp32[size_t(t) * E + e] = acc;
        }
    }
}

struct JoinStats {
    ComputeStats rank0{}, rank1{}, rank2{};
    std::vector<ComputeStats> ranks;
    uint64_t w1_fma = 0;
    uint64_t total_launches = 0, total_dependencies = 0, rank_barriers = 1u;
};

// full shared expert: post-write ffn_in BF16 -> shard W1 -> BF16 dense
// clamped-ReLU2 -> rank L256 W2 (dense or union sparse) -> split tree ->
// ascending-rank FP32 sum + BF16 shared output.
inline uint32_t run_shared_expert_from_post_write(
    const SharedExpertModel& m, const uint16_t* post_ffn_bf16, uint32_t T, uint32_t S,
    bool force_dense, uint32_t threshold, uint32_t mut, uint16_t* shared_out_bf16,
    JoinStats& js, bool act_no_clamp = false, bool act_naive_fmax = false) {
    js = JoinStats{};
    if (m.ranks.empty() || post_ffn_bf16 == nullptr || shared_out_bf16 == nullptr)
        return kErrPtr;
    if (T == 0u || T > kMaxTokens) return kErrRange;
    if (!is_pow2(S) || S > kMaxSplits) return kErrSplit;
    const size_t stride = size_t(T) * m.N;
    const uint32_t R = uint32_t(m.ranks.size());
    std::vector<std::vector<float>> partials(R);
    std::vector<std::vector<float>> rank_p(R);
    std::vector<const float*> rank_ptrs(R, nullptr);
    for (uint32_t r = 0u; r < R; ++r) {
        const auto& rr = m.ranks[r];
        if (rr.K == 0u || rr.w1_rowmajor.size() != size_t(rr.K) * m.D)
            return kErrShape;
        std::vector<uint16_t> mid(size_t(T) * rr.K);
        w1_activation_shard(rr, m.D, post_ffn_bf16, T, mid.data(), act_no_clamp,
                            act_naive_fmax, (mut & kMutNoFma) == 0u);
        js.w1_fma += uint64_t(T) * rr.K * m.D;
        partials[r].assign(size_t(S) * stride, 0.0f);
        ComputeStats st;
        const uint32_t e = compute_rank_partials(rr.w2_view, mid.data(), T, S, force_dense,
                                                 threshold, mut, partials[r].data(), st);
        if (e != kErrNone) return e;
        st.rank_reduce_read_bytes = 0u;
        if (S > 1u) {
            rank_p[r].assign(stride, 0.0f);
            reduce_splits(partials[r].data(), T, m.N, S, rank_p[r].data(), mut);
            rank_ptrs[r] = rank_p[r].data();
        } else {
            rank_ptrs[r] = partials[r].data();
        }
        js.ranks.push_back(st);
        js.total_launches += st.launches;
        js.total_dependencies += st.dependency_boundaries;
    }
    const uint32_t re = reduce_ranks(rank_ptrs, T, m.N, shared_out_bf16, mut);
    if (re != kErrNone) return re;
    for (auto& st : js.ranks) {
        st.rank_reduce_read_bytes = uint64_t(R) * T * m.N * 4u;
        st.rank_reduce_write_bytes = uint64_t(T) * m.N * 2u;
        st.cross_rank_barriers = 1u;
        st.launches += 1u; // cross-rank reduce+cast
        st.dependency_boundaries += 1u;
        js.total_launches += 1u;
        js.total_dependencies += 1u;
    }
    return kErrNone;
}

// Official fused wide-residual write (FP32 update+extra, FP32 coeffs, one BF16 store).
inline void wide_write_fused(const uint16_t* streams_bf16, const uint16_t* update_bf16,
                             const uint16_t* extra_bf16, const float* write_logit,
                             const float* retention_logit, uint32_t T, uint32_t N,
                             uint32_t streams, float max_forget, uint16_t* out_bf16) {
    for (uint32_t t = 0u; t < T; ++t) {
        for (uint32_t s = 0u; s < streams; ++s) {
            const float write = f32_mul(2.0f, sigmoid_host_f32(write_logit[s]));
            const float retention = f32_fma(sigmoid_host_f32(-retention_logit[s]),
                                             -max_forget, 1.0f);
            for (uint32_t n = 0u; n < N; ++n) {
                const size_t idx = size_t(t) * N + n;
                float upd = expand_bf16(update_bf16[idx]);
                if (extra_bf16 != nullptr)
                    upd = f32_add(upd, expand_bf16(extra_bf16[idx]));
                const float x = expand_bf16(streams_bf16[(size_t(t) * streams + s) * N + n]);
                const float y = f32_fma(upd, write, f32_mul(x, retention));
                out_bf16[(size_t(t) * streams + s) * N + n] = bf16_from_f32_rne(y);
            }
        }
    }
}

} // namespace d175
