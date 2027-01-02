#pragma once
// D5 Dual-Mode Block-Interleaved W2 layout contracts (MXFP4 routed + BF16 trunk).
// Self-contained, host/device-compatible, no dependencies on checkout sources.
// Payloads are exact byte permutations of canonical native W2 payloads.

#if defined(__FAST_MATH__)
#error "D5 layout requires strict IEEE float semantics"
#endif
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__HIPCC__) || defined(__HIP__) || defined(__HIP_DEVICE_COMPILE__)
#define D5_HD __host__ __device__ __forceinline__
#else
#define D5_HD inline
#endif

namespace d5 {

// ---- common constants ------------------------------------------------------
inline constexpr uint32_t kSectorBytes = 32u;
inline constexpr uint32_t kMaxTxBytes = 128u;
inline constexpr uint32_t kMxfp4Block = 32u;
inline constexpr uint32_t kMxfp4BlockBytes = 17u;
inline constexpr uint32_t kMxStripeRows = 64u;
inline constexpr uint32_t kMxGroupNeurons = 32u;
inline constexpr uint32_t kMxScaleBytes = 64u;
inline constexpr uint32_t kMxNeuronChunk = 32u;
inline constexpr uint32_t kMxTileBytes = 1088u;  // 64 scales + 32*32 nibbles
inline constexpr uint32_t kBfStripeRows = 16u;
inline constexpr uint32_t kBfBlockNeurons = 32u;
inline constexpr uint32_t kBfChunkBytes = 32u;
inline constexpr uint32_t kBfTileBytes = 1024u;  // 32 neurons * 16 BF16 * 2 B
inline constexpr uint32_t kMaxTokens = 8u;
inline constexpr uint32_t kMaxSplits = 8u;
inline constexpr uint32_t kMaxDim = 65536u;
inline constexpr uint32_t kMetaHeaderBytes = 64u;
inline constexpr uint32_t kMxMagic = 0x584D3544u;  // "D5MX"
inline constexpr uint32_t kBfMagic = 0x46423544u;  // "D5BF"
inline constexpr uint16_t kFormatVersion = 1u;

// Error bits (arithmetic low bits mirror the pinned native contract).
inline constexpr uint32_t kErrNone = 0u;
inline constexpr uint32_t kErrInvalidDim = 1u << 0;
inline constexpr uint32_t kErrScaleNaN = 1u << 1;
inline constexpr uint32_t kErrNonFiniteInput = 1u << 2;
inline constexpr uint32_t kErrNonFiniteCompute = 1u << 3;
inline constexpr uint32_t kErrLaunchContract = 1u << 5;
inline constexpr uint32_t kErrMeta = 1u << 8;
inline constexpr uint32_t kErrAlign = 1u << 9;
inline constexpr uint32_t kErrShape = 1u << 10;
inline constexpr uint32_t kErrSplit = 1u << 11;
inline constexpr uint32_t kErrForce = 1u << 12;
inline constexpr uint32_t kErrFlag = 1u << 13;
inline constexpr uint32_t kErrCap = 1u << 14;

// ---- byte / float helpers --------------------------------------------------
D5_HD constexpr uint32_t ceil_div_u32(uint32_t n, uint32_t d) {
    return d == 0u ? 0u : (n == 0u ? 0u : 1u + (n - 1u) / d);
}
D5_HD bool is_aligned(const void* p, uintptr_t align) {
    return p != nullptr && align != 0u &&
           ((reinterpret_cast<uintptr_t>(p) & (align - 1u)) == 0u);
}
D5_HD uint32_t f32_bits(float x) { return __builtin_bit_cast(uint32_t, x); }
D5_HD float bits_f32(uint32_t u) { return __builtin_bit_cast(float, u); }
D5_HD bool is_nan_bits(uint32_t u) {
    return (u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u;
}
D5_HD bool is_nonfinite_bits(uint32_t u) {
    return (u & 0x7F800000u) == 0x7F800000u;
}
D5_HD bool is_neg_zero_bits(uint32_t u) { return u == 0x80000000u; }
D5_HD bool is_zero_bits(uint32_t u) { return (u & 0x7FFFFFFFu) == 0u; }
D5_HD uint32_t quiet_nan_bits(uint32_t u) {
    return is_nan_bits(u) ? (u | 0x00400000u) : u;
}

D5_HD float d5_mul(float a, float b) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __fmul_rn(a, b);
#else
    const float r = a * b;
    if (!is_nan_bits(f32_bits(r))) return r;
    const uint32_t ab = f32_bits(a);
    const uint32_t bb = f32_bits(b);
    if (is_nan_bits(ab)) return bits_f32(quiet_nan_bits(ab));
    if (is_nan_bits(bb)) return bits_f32(quiet_nan_bits(bb));
    return bits_f32(0x7FC00000u);
#endif
}
D5_HD float d5_add(float a, float b) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __fadd_rn(a, b);
#else
    const float r = a + b;
    if (!is_nan_bits(f32_bits(r))) return r;
    const uint32_t ab = f32_bits(a);
    const uint32_t bb = f32_bits(b);
    if (is_nan_bits(ab)) return bits_f32(quiet_nan_bits(ab));
    if (is_nan_bits(bb)) return bits_f32(quiet_nan_bits(bb));
    return bits_f32(0x7FC00000u);
#endif
}
D5_HD float d5_fma(float a, float b, float c) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __fmaf_rn(a, b, c);
#else
    const float r = std::fma(a, b, c);
    if (!is_nan_bits(f32_bits(r))) return r;
    const uint32_t ab = f32_bits(a);
    const uint32_t bb = f32_bits(b);
    const uint32_t cb = f32_bits(c);
    if (is_nan_bits(ab)) return bits_f32(quiet_nan_bits(ab));
    if (is_nan_bits(bb)) return bits_f32(quiet_nan_bits(bb));
    if (is_nan_bits(cb)) return bits_f32(quiet_nan_bits(cb));
    return bits_f32(0x7FC00000u);
#endif
}

D5_HD uint16_t get_u16_le(const uint8_t* p) {
    return uint16_t(uint32_t(p[0]) | (uint32_t(p[1]) << 8u));
}
D5_HD uint32_t get_u32_le(const uint8_t* p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8u) | (uint32_t(p[2]) << 16u) |
           (uint32_t(p[3]) << 24u);
}
D5_HD uint64_t get_u64_le(const uint8_t* p) {
    return uint64_t(get_u32_le(p)) | (uint64_t(get_u32_le(p + 4)) << 32u);
}
D5_HD void put_u16_le(uint8_t* p, uint16_t v) {
    p[0] = uint8_t(v & 0xFFu);
    p[1] = uint8_t((v >> 8u) & 0xFFu);
}
D5_HD void put_u32_le(uint8_t* p, uint32_t v) {
    p[0] = uint8_t(v & 0xFFu);
    p[1] = uint8_t((v >> 8u) & 0xFFu);
    p[2] = uint8_t((v >> 16u) & 0xFFu);
    p[3] = uint8_t((v >> 24u) & 0xFFu);
}
D5_HD void put_u64_le(uint8_t* p, uint64_t v) {
    put_u32_le(p, uint32_t(v & 0xFFFFFFFFu));
    put_u32_le(p + 4, uint32_t(v >> 32u));
}

// ---- canonical MXFP4 decode / strict arithmetic ---------------------------
inline constexpr uint32_t kE2M1Bits[16] = {
    0x00000000u, 0x3F000000u, 0x3F800000u, 0x3FC00000u,
    0x40000000u, 0x40400000u, 0x40800000u, 0x40C00000u,
    0x00000000u, 0xBF000000u, 0xBF800000u, 0xBFC00000u,
    0xC0000000u, 0xC0400000u, 0xC0800000u, 0xC0C00000u,
};

D5_HD float scale_f32_ftz_safe(float val, uint8_t sc) {
    if (sc == 0xFFu) return bits_f32(0x7FC00000u);
    if (sc == 0u) return d5_mul(d5_mul(val, 0x1p-64f), 0x1p-63f);
    return d5_mul(val, bits_f32(uint32_t(sc) << 23u));
}

// Canonical native weight bits for all 4096 (nibble, scale) pairs.
// low 4 bits nibble, high 8 bits scale; error bits mirror v4 slow decode.
D5_HD uint32_t weight_bits_slow(uint32_t nib, uint32_t sc, uint32_t& local_err) {
    const float e = bits_f32(kE2M1Bits[nib & 15u]);
    const float w = scale_f32_ftz_safe(e, uint8_t(sc & 0xFFu));
    const uint32_t wb = f32_bits(w);
    local_err |= (sc == 0xFFu) ? kErrScaleNaN : 0u;
    local_err |= (sc != 0xFFu && is_nonfinite_bits(wb)) ? kErrNonFiniteCompute : 0u;
    return wb;
}
D5_HD uint32_t weight_bits_fast(uint32_t nib, uint32_t sc) {
    // Valid only for sc in [1,252].
    const float e = bits_f32(kE2M1Bits[nib & 15u]);
    const float s = bits_f32((sc & 0xFFu) << 23u);
    return f32_bits(d5_mul(e, s));
}
D5_HD float weight_bits_to_f32(uint32_t wb) { return bits_f32(wb); }

// GGML split-half 16-byte block nibble layout (canonical row/group block).
D5_HD uint32_t dense_nibble_byte_index(uint32_t j) {
    return (j >> 3u) * 4u + (j & 3u);
}
D5_HD uint32_t dense_nibble_shift(uint32_t j) {
    return ((j >> 2u) & 1u) * 4u;
}
D5_HD uint8_t dense_block_nibble(const uint8_t block16[16], uint32_t j) {
    return uint8_t((block16[dense_nibble_byte_index(j)] >> dense_nibble_shift(j)) & 0x0Fu);
}
D5_HD void set_dense_block_nibble(uint8_t block16[16], uint32_t j, uint8_t nib) {
    const uint32_t b = dense_nibble_byte_index(j);
    const uint32_t sh = dense_nibble_shift(j);
    block16[b] = uint8_t((block16[b] & ~(0x0Fu << sh)) | ((nib & 0x0Fu) << sh));
}

D5_HD float tree_reduce32_host(float lanes[32]) {
    for (uint32_t step = 16u; step > 0u; step >>= 1u)
        for (uint32_t j = 0u; j < step; ++j)
            lanes[j] = d5_add(lanes[j], lanes[j + step]);
    return lanes[0];
}

template <uint32_t S>
D5_HD float split_tree_reduce(const float* base, size_t stride) {
    static_assert(S >= 1u && (S & (S - 1u)) == 0u, "power-of-two splits");
    if constexpr (S == 1u) {
        return base[0];
    } else {
        const float lo = split_tree_reduce<S / 2u>(base, stride);
        const float hi = split_tree_reduce<S / 2u>(base + size_t(S / 2u) * stride,
                                                   stride);
        return d5_add(lo, hi);
    }
}

// ---- MXFP4 D5 layout -------------------------------------------------------
// Payload is a pure permutation of N*G*17 canonical bytes.
// Full stripe s, group g tile (1088 B):
//   [0,64)            scales for rows 64s..64s+63 (one byte per row)
//   [64+32j, +32)     neuron j nibble sector: row 2b low nibble, row 2b+1 high
// Tiles stored (s,g) stripe-major.
// Even tail rows T_e = (N%64)&~1: per group g, [T_e scales][32 chunks of T_e/2].
// Odd final row (if N odd): [16G nibbles][G scales] canonical row-major.
// Every byte offset is unique; inverse is exact including scale and tail bytes.

D5_HD uint32_t mx_groups(uint32_t K) { return K / kMxfp4Block; }
D5_HD uint64_t mx_payload_bytes(uint32_t N, uint32_t K) {
    return uint64_t(N) * uint64_t(K / kMxfp4Block) * uint64_t(kMxfp4BlockBytes);
}
D5_HD uint64_t mx_force_bytes(uint32_t K) {
    return uint64_t(K / kMxfp4Block) * 4u;
}
D5_HD uint64_t mx_meta_bytes(uint32_t K) {
    return uint64_t(kMetaHeaderBytes) + mx_force_bytes(K) + 1u;
}
D5_HD uint64_t mx_full_tiles(uint32_t N, uint32_t K) {
    return uint64_t(N / kMxStripeRows) * uint64_t(K / kMxfp4Block);
}
D5_HD uint64_t mx_tail_base(uint32_t N, uint32_t K) {
    return mx_full_tiles(N, K) * uint64_t(kMxTileBytes);
}
D5_HD uint32_t mx_tail_even_rows(uint32_t N) {
    return (N % kMxStripeRows) & ~1u;
}
D5_HD bool mx_has_odd_tail(uint32_t N) { return (N & 1u) != 0u; }
D5_HD uint64_t mx_odd_base(uint32_t N, uint32_t K) {
    const uint32_t G = K / kMxfp4Block;
    const uint32_t te = mx_tail_even_rows(N);
    return mx_tail_base(N, K) + uint64_t(G) * 17u * uint64_t(te);
}
D5_HD uint64_t mx_tile_offset(uint32_t K, uint32_t s, uint32_t g) {
    const uint32_t G = K / kMxfp4Block;
    return (uint64_t(s) * uint64_t(G) + uint64_t(g)) * uint64_t(kMxTileBytes);
}
D5_HD uint64_t mx_tail_group_offset(uint32_t N, uint32_t K, uint32_t g) {
    const uint32_t te = mx_tail_even_rows(N);
    return mx_tail_base(N, K) + uint64_t(g) * 17u * uint64_t(te);
}
D5_HD uint64_t mx_scale_offset(uint32_t N, uint32_t K, uint32_t g, uint32_t n) {
    const uint32_t G = K / kMxfp4Block;
    const uint32_t full_rows = (N / kMxStripeRows) * kMxStripeRows;
    if (n < full_rows) {
        const uint32_t s = n / kMxStripeRows;
        const uint32_t r = n % kMxStripeRows;
        return mx_tile_offset(K, s, g) + uint64_t(r);
    }
    if (mx_has_odd_tail(N) && n == N - 1u) {
        return mx_odd_base(N, K) + uint64_t(G) * 16u + uint64_t(g);
    }
    return mx_tail_group_offset(N, K, g) + uint64_t(n - full_rows);
}
D5_HD uint8_t mx_scale_at(const uint8_t* payload, uint32_t N, uint32_t K,
                          uint32_t g, uint32_t n) {
    return payload[mx_scale_offset(N, K, g, n)];
}
D5_HD uint8_t mx_nibble_at(const uint8_t* payload, uint32_t N, uint32_t K,
                           uint32_t g, uint32_t j, uint32_t n) {
    const uint32_t full_rows = (N / kMxStripeRows) * kMxStripeRows;
    if (n < full_rows) {
        const uint32_t s = n / kMxStripeRows;
        const uint32_t r = n % kMxStripeRows;
        const uint64_t off = mx_tile_offset(K, s, g) + uint64_t(kMxScaleBytes) +
                             uint64_t(j) * uint64_t(kMxNeuronChunk) +
                             uint64_t(r >> 1u);
        const uint8_t b = payload[off];
        return (r & 1u) ? uint8_t((b >> 4u) & 0x0Fu) : uint8_t(b & 0x0Fu);
    }
    if (mx_has_odd_tail(N) && n == N - 1u) {
        const uint64_t off = mx_odd_base(N, K) + uint64_t(g) * 16u;
        return dense_block_nibble(payload + off, j);
    }
    const uint32_t te = mx_tail_even_rows(N);
    const uint32_t rr = n - full_rows;
    const uint64_t off = mx_tail_group_offset(N, K, g) + uint64_t(te) +
                         uint64_t(j) * uint64_t(te >> 1u) + uint64_t(rr >> 1u);
    const uint8_t b = payload[off];
    return (rr & 1u) ? uint8_t((b >> 4u) & 0x0Fu) : uint8_t(b & 0x0Fu);
}

// Metadata serialization / validation for D5-MXFP4.
struct MxMetaInfo {
    uint32_t N = 0, K = 0, G = 0, F = 0, tail = 0;
    uint16_t stripe_rows = 0, flags = 0;
    uint64_t payload_bytes = 0, meta_bytes = 0, force_bytes = 0;
    uint32_t force_words = 0;
};

struct MxView {
    const uint8_t* payload = nullptr;
    const uint8_t* meta = nullptr;
    size_t payload_cap = 0, meta_cap = 0;
    MxMetaInfo info{};
};

D5_HD uint32_t mx_layout_error(uint32_t N, uint32_t K) {
    if (N == 0u || K == 0u || N > kMaxDim || K > kMaxDim ||
        (K % kMxfp4Block) != 0u)
        return kErrInvalidDim;
    return kErrNone;
}

inline uint32_t write_mx_meta(uint8_t* meta, size_t meta_cap, uint32_t N,
                              uint32_t K, const uint32_t* force_words,
                              uint8_t all_scales_normal) {
    const uint32_t dim = mx_layout_error(N, K);
    if (dim != kErrNone) return dim;
    if (meta == nullptr || force_words == nullptr) return kErrLaunchContract;
    const uint32_t G = K / kMxfp4Block;
    const uint64_t meta_bytes = mx_meta_bytes(K);
    if (meta_cap < meta_bytes) return kErrCap;
    if (all_scales_normal > 1u) return kErrFlag;
    uint8_t* p = meta;
    std::memset(p, 0, kMetaHeaderBytes);
    put_u32_le(p + 0, kMxMagic);
    put_u16_le(p + 4, kFormatVersion);
    put_u16_le(p + 6, 1u);  // format MXFP4
    put_u32_le(p + 8, N);
    put_u32_le(p + 12, K);
    put_u32_le(p + 16, G);
    put_u16_le(p + 20, uint16_t(kMxStripeRows));
    put_u16_le(p + 22, uint16_t(mx_has_odd_tail(N) ? 1u : 0u));
    put_u32_le(p + 24, N / kMxStripeRows);
    put_u32_le(p + 28, N % kMxStripeRows);
    put_u64_le(p + 32, mx_payload_bytes(N, K));
    put_u64_le(p + 40, meta_bytes);
    put_u32_le(p + 48, G);
    put_u32_le(p + 52, 0u);
    put_u64_le(p + 56, 0u);
    uint8_t* f = p + kMetaHeaderBytes;
    for (uint32_t g = 0u; g < G; ++g) put_u32_le(f + 4u * g, force_words[g]);
    f[4u * G] = all_scales_normal;
    return kErrNone;
}

inline uint32_t parse_mx_meta(const uint8_t* meta, size_t meta_cap, MxMetaInfo& out) {
    if (meta == nullptr || meta_cap < kMetaHeaderBytes) return kErrCap;
    const uint8_t* p = meta;
    if (get_u32_le(p + 0) != kMxMagic) return kErrMeta;
    if (get_u16_le(p + 4) != kFormatVersion || get_u16_le(p + 6) != 1u)
        return kErrMeta;
    out.N = get_u32_le(p + 8);
    out.K = get_u32_le(p + 12);
    out.G = get_u32_le(p + 16);
    out.stripe_rows = get_u16_le(p + 20);
    out.flags = get_u16_le(p + 22);
    out.F = get_u32_le(p + 24);
    out.tail = get_u32_le(p + 28);
    out.payload_bytes = get_u64_le(p + 32);
    out.meta_bytes = get_u64_le(p + 40);
    out.force_words = get_u32_le(p + 48);
    const uint32_t reserved32 = get_u32_le(p + 52);
    const uint64_t reserved64 = get_u64_le(p + 56);
    uint32_t err = mx_layout_error(out.N, out.K);
    if (err != kErrNone) return err;
    if (out.G != out.K / kMxfp4Block || out.stripe_rows != kMxStripeRows ||
        out.F != out.N / kMxStripeRows || out.tail != out.N % kMxStripeRows ||
        out.flags > 1u || ((out.flags & 1u) != (mx_has_odd_tail(out.N) ? 1u : 0u)))
        return kErrMeta;
    out.payload_bytes = mx_payload_bytes(out.N, out.K);
    out.force_bytes = mx_force_bytes(out.K);
    out.meta_bytes = mx_meta_bytes(out.K);
    out.force_words = out.G;
    if (get_u64_le(p + 32) != out.payload_bytes ||
        get_u64_le(p + 40) != out.meta_bytes ||
        get_u32_le(p + 48) != out.force_words || reserved32 != 0u || reserved64 != 0u)
        return kErrMeta;
    if (meta_cap < out.meta_bytes) return kErrCap;
    const uint8_t all_norm = meta[kMetaHeaderBytes + out.force_bytes];
    if (all_norm > 1u) return kErrFlag;
    return kErrNone;
}

inline uint32_t bind_mx(MxView& v, const uint8_t* payload, size_t payload_cap,
                        const uint8_t* meta, size_t meta_cap) {
    if (payload == nullptr || meta == nullptr) return kErrLaunchContract;
    if (!is_aligned(payload, kSectorBytes) || !is_aligned(meta, 4u))
        return kErrAlign;
    const uint32_t perr = parse_mx_meta(meta, meta_cap, v.info);
    if (perr != kErrNone) return perr;
    if (payload_cap < v.info.payload_bytes) return kErrCap;
    v.payload = payload;
    v.meta = meta;
    v.payload_cap = payload_cap;
    v.meta_cap = meta_cap;
    return kErrNone;
}
D5_HD uint32_t mx_force_mask(const uint8_t* meta, uint32_t g) {
    return get_u32_le(meta + kMetaHeaderBytes + 4u * g);
}
D5_HD uint8_t mx_all_scales_normal(const uint8_t* meta, uint32_t K) {
    return meta[kMetaHeaderBytes + mx_force_bytes(K)];
}

// ---- BF16 D5 layout --------------------------------------------------------
// Payload is a pure permutation of N*K*2 canonical BF16 bytes (LE u16).
// Full stripe s (16 output rows), block b (32 neurons, last compact):
//   tile start = s*K*32 + b*1024; chunk j at +j*32 holds 16 BF16 values.
// Tail rows (N%16) follow as canonical rowwise BF16 after full stripes.
// Total bytes = N*K*2, no payload padding.

D5_HD uint32_t bf_force_words(uint32_t K) { return ceil_div_u32(K, 32u); }
D5_HD uint64_t bf_payload_bytes(uint32_t N, uint32_t K) {
    return uint64_t(N) * uint64_t(K) * 2u;
}
D5_HD uint64_t bf_force_bytes(uint32_t K) {
    return uint64_t(bf_force_words(K)) * 4u;
}
D5_HD uint64_t bf_meta_bytes(uint32_t K) {
    return uint64_t(kMetaHeaderBytes) + bf_force_bytes(K);
}
D5_HD uint32_t bf_full_stripes(uint32_t N) { return N / kBfStripeRows; }
D5_HD uint32_t bf_tail_rows(uint32_t N) { return N % kBfStripeRows; }
D5_HD uint64_t bf_stripe_bytes(uint32_t K) { return uint64_t(K) * 32u; }
D5_HD uint64_t bf_tail_base(uint32_t N, uint32_t K) {
    return uint64_t(bf_full_stripes(N)) * bf_stripe_bytes(K);
}
D5_HD uint64_t bf_tile_offset(uint32_t K, uint32_t s, uint32_t b) {
    return uint64_t(s) * bf_stripe_bytes(K) + uint64_t(b) * uint64_t(kBfTileBytes);
}
D5_HD uint32_t bf_block_neurons(uint32_t K, uint32_t b) {
    const uint32_t remain = K - b * kBfBlockNeurons;
    return remain < kBfBlockNeurons ? remain : kBfBlockNeurons;
}
D5_HD uint64_t bf_chunk_offset(uint32_t N, uint32_t K, uint32_t k, uint32_t s) {
    const uint32_t b = k / kBfBlockNeurons;
    const uint32_t j = k % kBfBlockNeurons;
    (void)N;
    return bf_tile_offset(K, s, b) + uint64_t(j) * uint64_t(kBfChunkBytes);
}
D5_HD uint64_t bf16_offset(uint32_t N, uint32_t K, uint32_t k, uint32_t n) {
    const uint32_t full_rows = bf_full_stripes(N) * kBfStripeRows;
    if (n < full_rows) {
        const uint32_t s = n / kBfStripeRows;
        const uint32_t r = n % kBfStripeRows;
        return bf_chunk_offset(N, K, k, s) + uint64_t(r) * 2u;
    }
    return bf_tail_base(N, K) + uint64_t(n - full_rows) * uint64_t(K) * 2u +
           uint64_t(k) * 2u;
}
D5_HD uint16_t bf16_at(const uint8_t* payload, uint32_t N, uint32_t K, uint32_t k,
                       uint32_t n) {
    return get_u16_le(payload + bf16_offset(N, K, k, n));
}
D5_HD float expand_bf16(uint16_t w) { return bits_f32(uint32_t(w) << 16u); }
D5_HD bool is_nonfinite_bf16(uint16_t w) { return (w & 0x7F80u) == 0x7F80u; }

struct BfMetaInfo {
    uint32_t N = 0, K = 0, F = 0, tail = 0;
    uint16_t stripe_rows = 0, block_neurons = 0, flags = 0;
    uint64_t payload_bytes = 0, meta_bytes = 0, force_bytes = 0;
    uint32_t force_words = 0;
};
struct BfView {
    const uint8_t* payload = nullptr;
    const uint8_t* meta = nullptr;
    size_t payload_cap = 0, meta_cap = 0;
    BfMetaInfo info{};
};

D5_HD uint32_t bf_layout_error(uint32_t N, uint32_t K) {
    if (N == 0u || K == 0u || N > kMaxDim || K > kMaxDim) return kErrInvalidDim;
    return kErrNone;
}
inline uint32_t write_bf_meta(uint8_t* meta, size_t meta_cap, uint32_t N,
                              uint32_t K, const uint32_t* force_words) {
    const uint32_t dim = bf_layout_error(N, K);
    if (dim != kErrNone) return dim;
    if (meta == nullptr || force_words == nullptr) return kErrLaunchContract;
    const uint32_t W = bf_force_words(K);
    const uint64_t meta_bytes = bf_meta_bytes(K);
    if (meta_cap < meta_bytes) return kErrCap;
    uint8_t* p = meta;
    std::memset(p, 0, kMetaHeaderBytes);
    put_u32_le(p + 0, kBfMagic);
    put_u16_le(p + 4, kFormatVersion);
    put_u16_le(p + 6, 2u);  // format BF16
    put_u32_le(p + 8, N);
    put_u32_le(p + 12, K);
    put_u32_le(p + 16, kBfBlockNeurons);
    put_u16_le(p + 20, uint16_t(kBfStripeRows));
    put_u16_le(p + 22, 0u);
    put_u32_le(p + 24, bf_full_stripes(N));
    put_u32_le(p + 28, bf_tail_rows(N));
    put_u64_le(p + 32, bf_payload_bytes(N, K));
    put_u64_le(p + 40, meta_bytes);
    put_u32_le(p + 48, W);
    put_u32_le(p + 52, 0u);
    put_u64_le(p + 56, 0u);
    uint8_t* f = p + kMetaHeaderBytes;
    for (uint32_t i = 0u; i < W; ++i) put_u32_le(f + 4u * i, force_words[i]);
    return kErrNone;
}
inline uint32_t parse_bf_meta(const uint8_t* meta, size_t meta_cap, BfMetaInfo& out) {
    if (meta == nullptr || meta_cap < kMetaHeaderBytes) return kErrCap;
    const uint8_t* p = meta;
    if (get_u32_le(p + 0) != kBfMagic) return kErrMeta;
    if (get_u16_le(p + 4) != kFormatVersion || get_u16_le(p + 6) != 2u)
        return kErrMeta;
    const uint32_t block_field = get_u32_le(p + 16);
    out.N = get_u32_le(p + 8);
    out.K = get_u32_le(p + 12);
    out.stripe_rows = get_u16_le(p + 20);
    out.flags = get_u16_le(p + 22);
    out.F = get_u32_le(p + 24);
    out.tail = get_u32_le(p + 28);
    out.payload_bytes = get_u64_le(p + 32);
    out.meta_bytes = get_u64_le(p + 40);
    out.force_words = get_u32_le(p + 48);
    const uint32_t reserved32 = get_u32_le(p + 52);
    const uint64_t reserved64 = get_u64_le(p + 56);
    uint32_t err = bf_layout_error(out.N, out.K);
    if (err != kErrNone) return err;
    out.block_neurons = uint16_t(block_field);
    if (block_field != kBfBlockNeurons || out.stripe_rows != kBfStripeRows ||
        out.flags != 0u || out.F != bf_full_stripes(out.N) ||
        out.tail != bf_tail_rows(out.N) || out.force_words != bf_force_words(out.K))
        return kErrMeta;
    out.payload_bytes = bf_payload_bytes(out.N, out.K);
    out.force_bytes = bf_force_bytes(out.K);
    out.meta_bytes = bf_meta_bytes(out.K);
    if (get_u64_le(p + 32) != out.payload_bytes ||
        get_u64_le(p + 40) != out.meta_bytes || reserved32 != 0u || reserved64 != 0u)
        return kErrMeta;
    if (meta_cap < out.meta_bytes) return kErrCap;
    return kErrNone;
}
inline uint32_t bind_bf(BfView& v, const uint8_t* payload, size_t payload_cap,
                        const uint8_t* meta, size_t meta_cap) {
    if (payload == nullptr || meta == nullptr) return kErrLaunchContract;
    if (!is_aligned(payload, kSectorBytes) || !is_aligned(meta, 4u))
        return kErrAlign;
    const uint32_t perr = parse_bf_meta(meta, meta_cap, v.info);
    if (perr != kErrNone) return perr;
    if (payload_cap < v.info.payload_bytes) return kErrCap;
    v.payload = payload;
    v.meta = meta;
    v.payload_cap = payload_cap;
    v.meta_cap = meta_cap;
    return kErrNone;
}
D5_HD uint32_t bf_force_word(const uint8_t* meta, uint32_t w) {
    return get_u32_le(meta + kMetaHeaderBytes + 4u * w);
}
D5_HD bool bf_force_bit(const uint8_t* meta, uint32_t k) {
    return ((bf_force_word(meta, k >> 5u) >> (k & 31u)) & 1u) != 0u;
}

}  // namespace d5
