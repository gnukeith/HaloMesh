#pragma once
// Bitmask-gated neuron-major MXFP4 down_proj (W2) v2 specification.
//
// Target: gfx1151 (RDNA 3.5, wave32), M <= 4 verify-window tokens, top_k <= 10,
// F32 activations/output, packed MXFP4 (U8 E2M1 + per-32 E8M0, GGML split-half
// nibble order). 100% Tier-0 lossless: zero weight/precision modification.
//
// v2 layout (pure lossless permutation of native bytes; identical byte count):
//   nibbles: v2_nibble[k * (N/2) + (n >> 1)]  low nibble = even n, high = odd n
//   scales:  v2_scale[(k / 32) * N + n]        native UE8M0 byte per (n, g)
//   total:   N*K/2 + N*(K/32) = N*K*17/32 bytes per expert
//   Flash rank0/1 (N=1536, K=2400, G=75): 1,958,400 B/expert.
// A wave32 lane owns 4 contiguous output rows; a wave reads 32*2 = 64 contiguous
// nibble bytes (rows 4l..4l+3 of one neuron) and 32*4 = 128 contiguous scale bytes
// (4 rows of one group). Every request is sector-aligned and 100% useful.
//
// Arithmetic contract (bit-exact with dense W2 lane tree):
//   * lane j owns neuron k = j + 32*g, strict FMA over g ascending;
//   * tree reduction order 16, 8, 4, 2, 1 with strict adds (implemented as four
//     jj residue classes: Cjj = ((s_jj+s_jj+16)+(s_jj+8+s_jj+24)) +
//     ((s_jj+4+s_jj+20)+(s_jj+12+s_jj+28)), then D0=C0+C2, D1=C1+C3, E=D0+D1);
//   * a neuron is skipped only when its offline force_mask bit is clear (all N
//     weights finite) and mid[row*K + k] == 0.0f for every active token; if a leaf
//     sum is zero magnitude with a nonzero active input, or is NaN, the exact
//     dense g=0..G-1 chain is replayed so signed-zero and NaN results match dense;
//   * token chunks of at most 2 preserve per-token chains while bounding VGPRs.
// No FP64 anywhere. Device compilation never includes the host emulation block.

#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>

#if defined(__HIPCC__) || defined(__HIP__) || defined(__HIP_DEVICE_COMPILE__)
#define W2_HD __host__ __device__ __forceinline__
#else
#define W2_HD inline
#endif

namespace relu2w2 {

inline constexpr uint32_t kMxfp4Block = 32u;
inline constexpr uint32_t kMxfp4BlockBytes = 17u;
inline constexpr uint32_t kTopK = 10u;
inline constexpr uint32_t kMaxWindowTokens = 4u;
inline constexpr uint32_t kMaxCompactEntries = 40u;
inline constexpr uint32_t kMaxExpertId = 0xFFFEu;  // 0xFFFF reserved sentinel
inline constexpr uint16_t kNoExpert = 0xFFFFu;
inline constexpr uint32_t kLanes = 32u;
inline constexpr uint32_t kMaxBlocks = 256u;  // K <= 8192; g index fits uint8
inline constexpr uint32_t kMaxNeurons = kMaxBlocks * kMxfp4Block;
inline constexpr uint32_t kMaxGridDimYZ = 65535u;

// v2 tiling constants (block = 128 threads = 4 waves, one wave per jj class).
inline constexpr uint32_t kTileRows = 128u;
inline constexpr uint32_t kRowsPerLane = 4u;
inline constexpr uint32_t kTileWaves = 4u;

// Verified Flash 422B W2 geometry (Mistral 5 Flash squared_relu W2).
inline constexpr uint32_t kFlashHiddenDim = 5632u;
inline constexpr uint32_t kFlashExpertLatent = 1536u;  // N_w2 output rows
inline constexpr uint32_t kFlashExpertInter = 7168u;   // full-cluster K_w2
inline constexpr uint32_t kFlashRankNeurons[3] = {2400u, 2400u, 2368u};
inline constexpr uint32_t kFlashRankBlocks[3] = {75u, 75u, 74u};
inline constexpr uint32_t kFlashW2NibbleBytesPerNeuron = kFlashExpertLatent / 2u;
inline constexpr uint32_t kFlashW2ScaleBytesPerGroup = kFlashExpertLatent;
inline constexpr uint32_t kFlashW2BytesPerNeuronAvg =
    kFlashExpertLatent * kMxfp4BlockBytes / kMxfp4Block;
inline constexpr uint32_t kFlashW2ExpertBytesFull =
    kFlashExpertInter * kFlashW2BytesPerNeuronAvg;

static_assert(kFlashExpertLatent % kMxfp4Block == 0u, "N_w2 % 32");
static_assert(kFlashExpertInter % kMxfp4Block == 0u, "K_w2 % 32");
static_assert(kFlashRankNeurons[0] + kFlashRankNeurons[1] + kFlashRankNeurons[2] ==
                  kFlashExpertInter,
              "TP3 neuron shards must sum to 7168");
static_assert(kFlashRankNeurons[0] % kMxfp4Block == 0u &&
                  kFlashRankNeurons[1] % kMxfp4Block == 0u &&
                  kFlashRankNeurons[2] % kMxfp4Block == 0u,
              "TP3 neuron shards must be 32-block aligned");
static_assert(kFlashW2BytesPerNeuronAvg == 816u, "48 blocks * 17 B = 816 B/neuron");
static_assert(kFlashW2ExpertBytesFull == 5849088u, "50% of 11,698,176 B expert");
static_assert(kFlashRankNeurons[0] * kFlashW2NibbleBytesPerNeuron +
                      kFlashRankBlocks[0] * kFlashW2ScaleBytesPerGroup ==
                  1958400u,
              "rank0/1 W2 shard bytes");
static_assert(kFlashRankNeurons[2] * kFlashW2NibbleBytesPerNeuron +
                      kFlashRankBlocks[2] * kFlashW2ScaleBytesPerGroup ==
                  1932288u,
              "rank2 W2 shard bytes");
static_assert(kTileRows == kRowsPerLane * kLanes, "tile rows = 4 rows/lane * 32 lanes");
static_assert(kTileWaves == kMaxWindowTokens, "one wave per jj residue class");

inline constexpr uint32_t kErrNone = 0u;
inline constexpr uint32_t kErrInvalidDim = 1u << 0;
inline constexpr uint32_t kErrScaleNaN = 1u << 1;
inline constexpr uint32_t kErrNonFiniteInput = 1u << 2;
inline constexpr uint32_t kErrNonFiniteCompute = 1u << 3;
inline constexpr uint32_t kErrExpertOob = 1u << 4;
inline constexpr uint32_t kErrLaunchContract = 1u << 5;
inline constexpr uint32_t kErrRouteDuplicate = 1u << 6;
inline constexpr uint32_t kErrRouteTable = 1u << 7;

// ABI-identical to LD-AA1 / zeroscan CompactRouteEntry + CompactRouteTable.
struct alignas(8) CompactRouteEntry {
    uint16_t expert_id;       // 0..num_experts-1; kNoExpert = inactive sentinel
    uint8_t token_mask;       // bits 0..M-1 (4-bit verify window)
    uint8_t slot_indices[4];  // top_k slot index per active token m
    uint8_t reserved;         // must be 0
};
static_assert(sizeof(CompactRouteEntry) == 8u, "7 B payload + 1 B pad");
static_assert(alignof(CompactRouteEntry) == 8u, "entries must be 8-B aligned");
static_assert(offsetof(CompactRouteEntry, expert_id) == 0u, "expert_id offset");
static_assert(offsetof(CompactRouteEntry, token_mask) == 2u, "token_mask offset");
static_assert(offsetof(CompactRouteEntry, slot_indices) == 3u, "slot_indices offset");
static_assert(offsetof(CompactRouteEntry, reserved) == 7u, "reserved offset");

struct alignas(8) CompactRouteTable {
    static constexpr uint32_t kEntries = kMaxCompactEntries;
    CompactRouteEntry entries[kEntries];
};
static_assert(sizeof(CompactRouteTable) == 320u, "40 x 8 B aligned entries");

W2_HD constexpr uint32_t ceil_div_u32(uint32_t n, uint32_t d) {
    if (n == 0u || d == 0u) return 0u;
    return 1u + (n - 1u) / d;
}

W2_HD bool is_ptr_aligned(const void* p, size_t align) {
    return p != nullptr && align != 0u &&
           ((reinterpret_cast<uintptr_t>(p) & (align - 1u)) == 0u);
}

W2_HD uint32_t f32_to_bits(float x) { return __builtin_bit_cast(uint32_t, x); }
W2_HD float bits_to_f32(uint32_t u) { return __builtin_bit_cast(float, u); }
W2_HD bool is_finite_f32(float f) {
    return (f32_to_bits(f) & 0x7F800000u) != 0x7F800000u;
}

// Strict noncontracted FP32 ops. Device uses noncontracting RN intrinsics;
// host builds of tests use -ffp-contract=off -fno-fast-math.
W2_HD float v2_mul(float a, float b) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __fmul_rn(a, b);
#else
    return a * b;
#endif
}

W2_HD float v2_add(float a, float b) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __fadd_rn(a, b);
#else
    return a + b;
#endif
}

W2_HD float v2_fma(float a, float b, float c) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __fmaf_rn(a, b, c);
#else
    return fmaf(a, b, c);
#endif
}

// OCP E2M1 decode preserving signed zero (canonical reference path).
W2_HD float decode_e2m1_f32(uint8_t nibble) {
    const uint32_t m = nibble & 7u;
    const uint32_t mag = (m < 2u) ? (m * 0x3F000000u) : ((252u + m) << 22);
    const uint32_t sign = uint32_t(nibble & 8u) << 28;
    return bits_to_f32(mag | sign);
}

// FTZ-immune E8M0 scale apply (canonical reference path).
W2_HD float scale_f32_ftz_safe(float val, uint8_t e8m0) {
    if (e8m0 == 0xFFu) return bits_to_f32(0x7FC00000u);
    if (e8m0 == 0x00u) return v2_mul(v2_mul(val, 0x1p-64f), 0x1p-63f);
    return v2_mul(val, bits_to_f32(uint32_t(e8m0) << 23));
}

// Canonical GGML nibble canonicalization: nibble 0/8 decode to +0.
W2_HD float weight_from_panel(uint8_t nib, uint8_t s_code) {
    const float e = (nib == 8u || nib == 0u) ? 0.0f : decode_e2m1_f32(nib);
    return scale_f32_ftz_safe(e, s_code);
}

// Branchless kernel weight path: exact bit-for-bit equivalent to
// weight_from_panel(nib, sc) plus the same error bits, with fixed instruction
// count (selected w_zero/w_norm/qNaN, no divergent decode branches).
W2_HD uint32_t v2_weight_bits(uint32_t nib, uint32_t sc, uint32_t& local_err) {
    const uint32_t m = nib & 7u;
    const uint32_t mag = (m < 2u) ? (m * 0x3F000000u) : ((252u + m) << 22u);
    const uint32_t sign = (m != 0u) ? ((nib & 8u) << 28u) : 0u;
    const float e = bits_to_f32(mag | sign);
    const float w_norm = v2_mul(e, bits_to_f32((sc & 0xFFu) << 23u));
    const float w_zero = v2_mul(v2_mul(e, 0x1p-64f), 0x1p-63f);
    uint32_t wb = (sc == 0u) ? f32_to_bits(w_zero) : f32_to_bits(w_norm);
    wb = (sc == 0xFFu) ? 0x7FC00000u : wb;
    local_err |= (sc == 0xFFu) ? kErrScaleNaN : 0u;
    const bool nonfinite = ((wb & 0x7F800000u) == 0x7F800000u);
    local_err |= (nonfinite && sc != 0xFFu) ? kErrNonFiniteCompute : 0u;
    return wb;
}

// Fast path for E8M0 scales in 1..252: every E2M1 weight is finite (max
// 6 * 2^125 < FLT_MAX), so no zero-scale/NaN/overflow handling or weight error
// flags are needed. Unit-tested bit-identical to v2_weight_bits on 1..252.
W2_HD uint32_t v2_weight_fast_bits(uint32_t nib, uint32_t sc) {
    const uint32_t m = nib & 7u;
    const uint32_t mag = (m < 2u) ? (m * 0x3F000000u) : ((252u + m) << 22u);
    const uint32_t sign = (nib & 8u) << 28u;
    const uint32_t eb = (m == 0u) ? 0u : (mag | sign);
    return f32_to_bits(v2_mul(bits_to_f32(eb), bits_to_f32(sc << 23u)));
}

// Nonzero iff any of the four scale bytes is outside 1..252 (byte 0 or >=253).
W2_HD uint32_t v2_scale_word_bad(uint32_t sw) {
    const uint32_t zero_bad = (sw - 0x01010101u) & ~sw & 0x80808080u;
    const uint32_t ge253_bad =
        (((sw & 0x7F7F7F7Fu) + 0x03030303u) & 0x80808080u) & (sw & 0x80808080u);
    return zero_bad | ge253_bad;
}

// Dense GGML 16-B block nibble layout (host canonical reference / pack only).
W2_HD uint32_t dense_nibble_byte_index(uint32_t j) {
    return (j >> 3) * 4u + (j & 3u);
}
W2_HD uint32_t dense_nibble_shift(uint32_t j) {
    return ((j >> 2) & 1u) * 4u;
}
W2_HD uint8_t dense_block_nibble(const uint8_t block16[16], uint32_t j) {
    return uint8_t((block16[dense_nibble_byte_index(j)] >> dense_nibble_shift(j)) & 0x0Fu);
}

// v2 layout helpers.
W2_HD constexpr uint32_t v2_nibble_bytes(uint32_t N, uint32_t K) {
    return (N / 2u) * K;
}
W2_HD constexpr uint32_t v2_scale_bytes(uint32_t N, uint32_t K) {
    return N * (K / kMxfp4Block);
}
W2_HD constexpr uint32_t v2_total_bytes(uint32_t N, uint32_t K) {
    return v2_nibble_bytes(N, K) + v2_scale_bytes(N, K);
}
W2_HD constexpr uint32_t dense_w2_bytes(uint32_t N, uint32_t K) {
    return N * (K / kMxfp4Block) * kMxfp4BlockBytes;
}
W2_HD size_t v2_nibble_offset(uint32_t N, uint32_t k, uint32_t n) {
    return size_t(k) * size_t(N >> 1) + size_t(n >> 1);
}
W2_HD size_t v2_scale_offset(uint32_t N, uint32_t g, uint32_t n) {
    return size_t(g) * size_t(N) + size_t(n);
}
W2_HD uint8_t v2_nibble_at(const uint8_t* v2_nibbles, uint32_t N, uint32_t k,
                           uint32_t n) {
    const uint8_t b = v2_nibbles[v2_nibble_offset(N, k, n)];
    return (n & 1u) != 0u ? uint8_t((b >> 4) & 0x0Fu) : uint8_t(b & 0x0Fu);
}
W2_HD uint8_t v2_scale_at(const uint8_t* v2_scales, uint32_t N, uint32_t g,
                          uint32_t n) {
    return v2_scales[v2_scale_offset(N, g, n)];
}

// Shared 4-row accumulator for a chunk of CT in {1,2} tokens.
template <uint32_t CT>
struct Acc4 {
    float v[CT][4];
};

template <uint32_t CT>
W2_HD void acc4_zero(Acc4<CT>& a) {
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
    for (uint32_t t = 0u; t < CT; ++t) {
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
        for (uint32_t r = 0u; r < 4u; ++r) a.v[t][r] = 0.0f;
    }
}

template <uint32_t CT>
W2_HD void acc4_add_inplace(Acc4<CT>& dst, const Acc4<CT>& src) {
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
    for (uint32_t t = 0u; t < CT; ++t) {
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
        for (uint32_t r = 0u; r < 4u; ++r)
            dst.v[t][r] = v2_add(dst.v[t][r], src.v[t][r]);
    }
}

// ---------------------------------------------------------------------------
// Dimension and route-table validators (same contract as v1).
// ---------------------------------------------------------------------------
W2_HD uint32_t w2_dim_error(uint32_t M, uint32_t N, uint32_t K, uint32_t top_k,
                            uint32_t num_experts) {
    if (M == 0u || M > kMaxWindowTokens || N == 0u || (N % kMxfp4Block) != 0u ||
        K == 0u || (K % kMxfp4Block) != 0u || K > kMaxNeurons || top_k == 0u ||
        top_k > kTopK || num_experts == 0u || num_experts > kMaxExpertId ||
        M * top_k > kMaxCompactEntries)
        return kErrInvalidDim;
    return kErrNone;
}

W2_HD uint32_t compact_dim_error(uint32_t M, uint32_t top_k, uint32_t num_experts) {
    if (M == 0u || M > kMaxWindowTokens || top_k == 0u || top_k > kTopK ||
        num_experts == 0u || num_experts > kMaxExpertId ||
        M * top_k > kMaxCompactEntries)
        return kErrInvalidDim;
    return kErrNone;
}

W2_HD uint32_t route_entry_error(const CompactRouteEntry& e, uint32_t M, uint32_t top_k,
                                 uint32_t num_experts) {
    if (e.reserved != 0u) return kErrRouteTable;
    const uint32_t eid = uint32_t(e.expert_id);
    if (eid == uint32_t(kNoExpert)) {
        const bool clean = e.token_mask == 0u && e.slot_indices[0] == 0u &&
                           e.slot_indices[1] == 0u && e.slot_indices[2] == 0u &&
                           e.slot_indices[3] == 0u;
        return clean ? kErrNone : kErrRouteTable;
    }
    if (eid >= num_experts) return kErrExpertOob;
    const uint32_t mask = uint32_t(e.token_mask);
    if (mask == 0u || (mask & ~((1u << M) - 1u)) != 0u) return kErrRouteTable;
    for (uint32_t m = 0u; m < kMaxWindowTokens; ++m) {
        if ((mask & (1u << m)) != 0u && e.slot_indices[m] >= top_k)
            return kErrRouteTable;
    }
    return kErrNone;
}

// Compact active token rows in m ascending order (validated entry only).
W2_HD void entry_active_rows(const CompactRouteEntry& e, uint32_t top_k, uint32_t& C,
                             uint32_t& o0, uint32_t& o1, uint32_t& o2, uint32_t& o3) {
    uint32_t c = 0u, a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
    const uint32_t mask = uint32_t(e.token_mask);
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
    for (uint32_t m = 0u; m < kMaxWindowTokens; ++m) {
        if ((mask & (1u << m)) != 0u) {
            const uint32_t o = m * top_k + uint32_t(e.slot_indices[m]);
            if (c == 0u) a0 = o;
            else if (c == 1u) a1 = o;
            else if (c == 2u) a2 = o;
            else a3 = o;
            ++c;
        }
    }
    C = c;
    o0 = a0;
    o1 = a1;
    o2 = a2;
    o3 = a3;
}

W2_HD uint32_t compact_route_table_impl(const int32_t* ids, uint32_t M, uint32_t top_k,
                                        uint32_t num_experts, CompactRouteTable* table,
                                        uint32_t* out_U) {
    if (ids == nullptr || table == nullptr) return kErrLaunchContract;
    const uint32_t dim_err = compact_dim_error(M, top_k, num_experts);
    if (dim_err != kErrNone) return dim_err;
    for (uint32_t i = 0u; i < kMaxCompactEntries; ++i) {
        CompactRouteEntry z{};
        z.expert_id = kNoExpert;
        z.token_mask = 0u;
        z.slot_indices[0] = 0u;
        z.slot_indices[1] = 0u;
        z.slot_indices[2] = 0u;
        z.slot_indices[3] = 0u;
        z.reserved = 0u;
        table->entries[i] = z;
    }
    uint32_t U = 0u;
    uint32_t err = kErrNone;
    const uint32_t total = M * top_k;
    for (uint32_t q = 0u; q < total; ++q) {
        const int32_t eid = ids[q];
        if (eid == -1) continue;
        if (eid < -1 || static_cast<uint32_t>(eid) >= num_experts) {
            err |= kErrExpertOob;
            continue;
        }
        uint32_t idx = kMaxCompactEntries;
        for (uint32_t i = 0u; i < U; ++i) {
            if (table->entries[i].expert_id == static_cast<uint16_t>(eid)) {
                idx = i;
                break;
            }
        }
        if (idx == kMaxCompactEntries) {
            idx = U;
            CompactRouteEntry z{};
            z.expert_id = static_cast<uint16_t>(eid);
            z.token_mask = 0u;
            z.slot_indices[0] = 0u;
            z.slot_indices[1] = 0u;
            z.slot_indices[2] = 0u;
            z.slot_indices[3] = 0u;
            z.reserved = 0u;
            table->entries[U] = z;
            ++U;
        }
        const uint32_t m = q / top_k;
        const uint32_t sl = q % top_k;
        const uint32_t bit = 1u << m;
        if ((uint32_t(table->entries[idx].token_mask) & bit) != 0u) {
            err |= kErrRouteDuplicate;
            continue;
        }
        table->entries[idx].token_mask =
            static_cast<uint8_t>(uint32_t(table->entries[idx].token_mask) | bit);
        table->entries[idx].slot_indices[m] = static_cast<uint8_t>(sl);
    }
    if (out_U != nullptr) *out_U = U;
    return err;
}

// Launch validators (shared by host tests and kernel entry checks).
W2_HD bool w2_v2_dense_bad_launch(const void* mid, const void* nibbles, const void* scales,
                                  const void* route, const void* out, const void* err_flag,
                                  uint32_t block_x, uint32_t block_y, uint32_t block_z,
                                  uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                                  uint32_t N) {
    return block_x != kTileRows || block_y != 1u || block_z != 1u ||
           grid_x < ceil_div_u32(N, kTileRows) || grid_x > kMaxGridDimYZ ||
           grid_y != 1u || grid_z == 0u || grid_z > kMaxCompactEntries ||
           !is_ptr_aligned(mid, 4u) || !is_ptr_aligned(nibbles, 2u) ||
           !is_ptr_aligned(scales, 4u) || !is_ptr_aligned(route, 8u) ||
           !is_ptr_aligned(out, 4u) ||
           (err_flag != nullptr && !is_ptr_aligned(err_flag, 4u));
}

W2_HD bool w2_v2_gated_bad_launch(const void* mid, const void* nibbles,
                                  const void* scales, const void* route,
                                  const void* counts, const void* glists, const void* out,
                                  const void* err_flag, uint32_t block_x, uint32_t block_y,
                                  uint32_t block_z, uint32_t grid_x, uint32_t grid_y,
                                  uint32_t grid_z, uint32_t N) {
    return block_x != kTileRows || block_y != 1u || block_z != 1u ||
           grid_x < ceil_div_u32(N, kTileRows) || grid_x > kMaxGridDimYZ ||
           grid_y != 1u || grid_z == 0u || grid_z > kMaxCompactEntries ||
           !is_ptr_aligned(mid, 4u) || !is_ptr_aligned(nibbles, 2u) ||
           !is_ptr_aligned(scales, 4u) || !is_ptr_aligned(route, 8u) ||
           !is_ptr_aligned(counts, 2u) || glists == nullptr ||
           !is_ptr_aligned(out, 4u) ||
           (err_flag != nullptr && !is_ptr_aligned(err_flag, 4u));
}

W2_HD bool bitmask_build_bad_launch(const void* mid, const void* force_masks,
                                    const void* route, const void* masks,
                                    const void* counts, const void* glists,
                                    const void* err_flag, uint32_t block_x, uint32_t block_y,
                                    uint32_t block_z, uint32_t grid_x, uint32_t grid_y,
                                    uint32_t grid_z, uint32_t U) {
    return block_x != kTileRows || block_y != 1u || block_z != 1u ||
           grid_x < ceil_div_u32(U, 4u) || grid_x > kMaxGridDimYZ || grid_y != 1u ||
           grid_z != 1u || !is_ptr_aligned(mid, 4u) ||
           !is_ptr_aligned(force_masks, 4u) || !is_ptr_aligned(route, 8u) ||
           !is_ptr_aligned(masks, 4u) || !is_ptr_aligned(counts, 2u) ||
           glists == nullptr ||
           (err_flag != nullptr && !is_ptr_aligned(err_flag, 4u));
}

// ---------------------------------------------------------------------------
// Host-only helpers (excluded from device compilation).
// ---------------------------------------------------------------------------
#if !defined(__HIP_DEVICE_COMPILE__)

// Lossless pack canonical dense MXFP4 -> v2 neuron-major layout. Byte total is
// unchanged. force_masks[g] records bit j when any row weight of neuron (g,j) is
// non-finite (E8M0 0xFF or overflow/Inf), so runtime never skips it.
inline void pack_w2_v2_layout(const uint8_t* dense_scales, const uint8_t* dense_nibbles,
                              uint32_t N, uint32_t K, uint8_t* v2_nibbles,
                              uint8_t* v2_scales, uint32_t* force_masks) {
    const uint32_t G = K / kMxfp4Block;
    const uint32_t N2 = N >> 1;
    for (size_t i = 0; i < size_t(K) * N2; ++i) v2_nibbles[i] = 0u;
    for (uint32_t g = 0u; g < G; ++g) force_masks[g] = 0u;
    for (uint32_t n0 = 0u; n0 < N; n0 += kMxfp4Block) {
        for (uint32_t n = n0; n < n0 + kMxfp4Block; ++n) {
            for (uint32_t g = 0u; g < G; ++g) {
                v2_scales[v2_scale_offset(N, g, n)] = dense_scales[size_t(n) * G + g];
            }
        }
        for (uint32_t g = 0u; g < G; ++g) {
            uint8_t tile[kMxfp4Block][kMxfp4Block / 2u];
            for (uint32_t j = 0u; j < kMxfp4Block; ++j)
                for (uint32_t b = 0u; b < kMxfp4Block / 2u; ++b) tile[j][b] = 0u;
            uint32_t fm = 0u;
            for (uint32_t r = 0u; r < kMxfp4Block; ++r) {
                const uint32_t n = n0 + r;
                const uint8_t sc = dense_scales[size_t(n) * G + g];
                const uint8_t* blk = dense_nibbles + (size_t(n) * G + g) * 16u;
                for (uint32_t j = 0u; j < kMxfp4Block; ++j) {
                    const uint8_t q = dense_block_nibble(blk, j);
                    if ((r & 1u) == 0u)
                        tile[j][r >> 1] = uint8_t(tile[j][r >> 1] | q);
                    else
                        tile[j][r >> 1] =
                            uint8_t(tile[j][r >> 1] | uint8_t(q << 4));
                    if (!is_finite_f32(weight_from_panel(q, sc))) fm |= (1u << j);
                }
            }
            force_masks[g] |= fm;
            for (uint32_t j = 0u; j < kMxfp4Block; ++j) {
                const uint32_t k = (g << 5) + j;
                std::memcpy(v2_nibbles + size_t(k) * N2 + (n0 >> 1), tile[j],
                            kMxfp4Block / 2u);
            }
        }
    }
}

struct HostWeightTable {
    float v[256][16];
};

inline void fill_host_weight_table(HostWeightTable& t) {
    for (uint32_t sc = 0u; sc < 256u; ++sc)
        for (uint32_t nib = 0u; nib < 16u; ++nib)
            t.v[sc][nib] = weight_from_panel(uint8_t(nib), uint8_t(sc));
}

inline float tree_reduce32_host(const float lanes[32]) {
    float t[32];
    for (uint32_t i = 0u; i < 32u; ++i) t[i] = lanes[i];
    for (uint32_t s = 16u; s > 0u; s >>= 1u)
        for (uint32_t j = 0u; j < s; ++j) t[j] = v2_add(t[j], t[j + s]);
    return t[0];
}

// Host reference for the 1-wave bitmask/list builder (same behavior as device).
inline uint32_t build_entry_masks_lists_host(
    const float* mid, const CompactRouteEntry& e, uint32_t M, uint32_t K, uint32_t top_k,
    uint32_t num_experts, const uint32_t* force_mask, uint32_t* masks_out,
    uint16_t* counts_out, uint8_t* glists_out) {
    const uint32_t ent_err = route_entry_error(e, M, top_k, num_experts);
    if (ent_err != kErrNone) return ent_err;
    const uint32_t G = K / kMxfp4Block;
    if (G == 0u || G > kMaxBlocks) return kErrInvalidDim;
    for (uint32_t g = 0u; g < G; ++g) masks_out[g] = 0u;
    if (e.expert_id == kNoExpert) {
        for (uint32_t j = 0u; j < 32u; ++j) counts_out[j] = 0u;
        for (size_t i = 0; i < size_t(32u) * G; ++i) glists_out[i] = 0u;
        return kErrNone;
    }
    uint32_t C, o0, o1, o2, o3;
    entry_active_rows(e, top_k, C, o0, o1, o2, o3);
    const uint32_t rows[4] = {o0, o1, o2, o3};
    (void)M;
    for (uint32_t g = 0u; g < G; ++g) {
        uint32_t word = (force_mask != nullptr) ? force_mask[g] : 0u;
        for (uint32_t j = 0u; j < kMxfp4Block; ++j) {
            const uint32_t k = (g << 5) + j;
            bool act = ((word >> j) & 1u) != 0u;
            for (uint32_t t = 0u; t < C; ++t) {
                if (mid[size_t(rows[t]) * K + k] != 0.0f) act = true;
            }
            if (act) word |= (1u << j);
        }
        masks_out[g] = word;
    }
    for (uint32_t j = 0u; j < 32u; ++j) {
        uint32_t cnt = 0u;
        for (uint32_t g = 0u; g < G; ++g) {
            if (((masks_out[g] >> j) & 1u) != 0u) {
                glists_out[size_t(j) * G + cnt] = uint8_t(g);
                ++cnt;
            }
        }
        counts_out[j] = uint16_t(cnt);
    }
    return kErrNone;
}

// Canonical CPU reference for one entry (dense row-major MXFP4 arrays for one
// expert base; output slot rows mapped via entry_active_rows).
inline uint32_t run_w2_canonical_dense_entry_host(
    const float* mid, const uint8_t* dense_scales_e, const uint8_t* dense_nibbles_e,
    const CompactRouteEntry& e, uint32_t M, uint32_t N, uint32_t K, uint32_t top_k,
    uint32_t num_experts, const HostWeightTable& wt, float* slot_out) {
    const uint32_t ent_err = route_entry_error(e, M, top_k, num_experts);
    if (ent_err != kErrNone) return ent_err;
    if (e.expert_id == kNoExpert) return kErrNone;
    uint32_t C, o0, o1, o2, o3;
    entry_active_rows(e, top_k, C, o0, o1, o2, o3);
    const uint32_t out_idx[4] = {o0, o1, o2, o3};
    const uint32_t G = K / kMxfp4Block;
    uint32_t err = kErrNone;
    for (uint32_t n = 0u; n < N; ++n) {
        alignas(32) float lanes[4][32] = {};
        for (uint32_t g = 0u; g < G; ++g) {
            const uint8_t sc = dense_scales_e[size_t(n) * G + g];
            if (sc == 0xFFu) err |= kErrScaleNaN;
            const uint8_t* blk = dense_nibbles_e + (size_t(n) * G + g) * 16u;
            for (uint32_t j = 0u; j < kMxfp4Block; ++j) {
                const uint8_t nib = dense_block_nibble(blk, j);
                const float w = wt.v[sc][nib];
                if (sc != 0xFFu && !is_finite_f32(w)) err |= kErrNonFiniteCompute;
                const uint32_t kcol = (g << 5) + j;
                for (uint32_t t = 0u; t < C; ++t) {
                    const float x = mid[size_t(out_idx[t]) * K + kcol];
                    if (!is_finite_f32(x)) err |= kErrNonFiniteInput;
                    lanes[t][j] = v2_fma(w, x, lanes[t][j]);
                }
            }
        }
        for (uint32_t t = 0u; t < C; ++t) {
            const float total = tree_reduce32_host(lanes[t]);
            if (!is_finite_f32(total)) err |= kErrNonFiniteCompute;
            slot_out[size_t(out_idx[t]) * N + n] = total;
        }
    }
    return err;
}

// Host table lookup + exact kernel error-flag semantics (unit-tested against
// v2_weight_bits over all 4096 (sc, nib) pairs).
inline float host_table_weight(const HostWeightTable& wt, uint32_t nib, uint32_t sc,
                               uint32_t& err) {
    const float w = wt.v[sc][nib];
    if (sc == 0xFFu) err |= kErrScaleNaN;
    if (sc != 0xFFu && !is_finite_f32(w)) err |= kErrNonFiniteCompute;
    return w;
}

template <uint32_t CT>
inline void host_v2_apply_g(uint32_t g, uint32_t j, uint32_t N, uint32_t row_base,
                            const uint8_t* v2_nibbles_e, const uint8_t* v2_scales_e,
                            const float* x0, const float* x1, const HostWeightTable& wt,
                            Acc4<CT>& acc, uint32_t& err) {
    const uint32_t k = (g << 5) + j;
    uint16_t nw = 0u;
    std::memcpy(&nw, v2_nibbles_e + size_t(k) * size_t(N >> 1) + size_t(row_base >> 1), 2u);
    uint32_t sw = 0u;
    std::memcpy(&sw, v2_scales_e + size_t(g) * size_t(N) + size_t(row_base), 4u);
    float xv[CT];
    xv[0] = x0[k];
    if (!is_finite_f32(xv[0])) err |= kErrNonFiniteInput;
    if constexpr (CT >= 2u) {
        xv[1] = x1[k];
        if (!is_finite_f32(xv[1])) err |= kErrNonFiniteInput;
    }
    for (uint32_t r = 0u; r < 4u; ++r) {
        const uint32_t nib = (uint32_t(nw) >> (4u * r)) & 0x0Fu;
        const uint32_t sc = (sw >> (8u * r)) & 0xFFu;
        const float w = host_table_weight(wt, nib, sc, err);
        acc.v[0][r] = v2_fma(w, xv[0], acc.v[0][r]);
        if constexpr (CT >= 2u) acc.v[1][r] = v2_fma(w, xv[1], acc.v[1][r]);
    }
}

template <uint32_t CT>
inline void host_v2_dense_body(uint32_t j, uint32_t G, uint32_t N, uint32_t row_base,
                               const uint8_t* v2_nibbles_e, const uint8_t* v2_scales_e,
                               const float* x0, const float* x1, const HostWeightTable& wt,
                               Acc4<CT>& acc, uint32_t& err) {
    acc4_zero(acc);
    for (uint32_t g = 0u; g < G; ++g)
        host_v2_apply_g<CT>(g, j, N, row_base, v2_nibbles_e, v2_scales_e, x0, x1, wt,
                            acc, err);
}

template <uint32_t CT, bool kGated>
inline void host_v2_leaf(uint32_t j, const uint8_t* list, uint32_t count, uint32_t G,
                         uint32_t N, uint32_t row_base, const uint8_t* v2_nibbles_e,
                         const uint8_t* v2_scales_e, const float* x0, const float* x1,
                         const HostWeightTable& wt, Acc4<CT>& acc, uint32_t& err) {
    if constexpr (!kGated) {
        host_v2_dense_body<CT>(j, G, N, row_base, v2_nibbles_e, v2_scales_e, x0, x1, wt,
                               acc, err);
        return;
    }
    acc4_zero(acc);
    if (count == 0u) return;
    for (uint32_t i = 0u; i < count; ++i) {
        const uint32_t g = uint32_t(list[i]);
        host_v2_apply_g<CT>(g, j, N, row_base, v2_nibbles_e, v2_scales_e, x0, x1, wt,
                            acc, err);
    }
    bool replay = false;
    for (uint32_t t = 0u; t < CT; ++t) {
        bool zero_seen = false;
        for (uint32_t r = 0u; r < 4u; ++r) {
            const uint32_t ab = f32_to_bits(acc.v[t][r]);
            if ((ab & 0x7FFFFFFFu) == 0u) zero_seen = true;
            if (((ab & 0x7F800000u) == 0x7F800000u) && ((ab & 0x007FFFFFu) != 0u))
                replay = true;
        }
        if (zero_seen) {
            const float* xt = (t == 0u) ? x0 : x1;
            for (uint32_t i = 0u; i < count; ++i) {
                const uint32_t g = uint32_t(list[i]);
                if (xt[(g << 5) + j] != 0.0f) {
                    replay = true;
                    break;
                }
            }
        }
    }
    if (replay) {
        host_v2_dense_body<CT>(j, G, N, row_base, v2_nibbles_e, v2_scales_e, x0, x1, wt,
                               acc, err);
    }
}

template <uint32_t CT, bool kGated>
inline void host_v2_wave_pass(uint32_t jj, uint32_t N, uint32_t row_base,
                              const uint8_t* v2_nibbles_e, const uint8_t* v2_scales_e,
                              const uint16_t* counts_z, const uint8_t* glists_z,
                              const float* mid, const uint32_t out_idx[4],
                              uint32_t chunk_base, uint32_t K, const HostWeightTable& wt,
                              float s_cj[4][4][4], uint32_t& err) {
    const uint32_t G = K / kMxfp4Block;
    const float* x0 = mid + size_t(out_idx[chunk_base]) * size_t(K);
    const float* x1 = (CT == 2u) ? mid + size_t(out_idx[chunk_base + 1u]) * size_t(K) : x0;
    const uint8_t* null_list = nullptr;
    Acc4<CT> accA, accB, accC;
    auto leaf = [&](uint32_t j, Acc4<CT>& acc) {
        if constexpr (kGated) {
            host_v2_leaf<CT, true>(j, glists_z + size_t(j) * G, uint32_t(counts_z[j]), G,
                                   N, row_base, v2_nibbles_e, v2_scales_e, x0, x1, wt, acc,
                                   err);
        } else {
            host_v2_leaf<CT, false>(j, null_list, G, G, N, row_base, v2_nibbles_e,
                                    v2_scales_e, x0, x1, wt, acc, err);
        }
    };
    leaf(jj, accA);
    leaf(jj + 16u, accB);
    acc4_add_inplace(accA, accB);  // A0 = s_jj + s_jj+16
    leaf(jj + 8u, accB);
    leaf(jj + 24u, accC);
    acc4_add_inplace(accB, accC);  // A8 = s_jj+8 + s_jj+24
    acc4_add_inplace(accA, accB);  // B0 = A0 + A8
    for (uint32_t t = 0u; t < CT; ++t)
        for (uint32_t r = 0u; r < 4u; ++r)
            s_cj[jj][chunk_base + t][r] = accA.v[t][r];
    leaf(jj + 4u, accA);
    leaf(jj + 20u, accB);
    acc4_add_inplace(accA, accB);  // A4 = s_jj+4 + s_jj+20
    leaf(jj + 12u, accB);
    leaf(jj + 28u, accC);
    acc4_add_inplace(accB, accC);  // A12 = s_jj+12 + s_jj+28
    acc4_add_inplace(accA, accB);  // B4 = A4 + A12
    for (uint32_t t = 0u; t < CT; ++t)
        for (uint32_t r = 0u; r < 4u; ++r) accB.v[t][r] = s_cj[jj][chunk_base + t][r];
    acc4_add_inplace(accB, accA);  // Cjj = B0 + B4
    for (uint32_t t = 0u; t < CT; ++t)
        for (uint32_t r = 0u; r < 4u; ++r)
            s_cj[jj][chunk_base + t][r] = accB.v[t][r];
}

template <uint32_t CT, bool kGated>
inline void host_v2_rowgroup_chunk(uint32_t chunk_base, uint32_t K, uint32_t N,
                                   const uint8_t* v2_nibbles_e, const uint8_t* v2_scales_e,
                                   const uint16_t* counts_z, const uint8_t* glists_z,
                                   const float* mid, const uint32_t out_idx[4],
                                   uint32_t row_base, const HostWeightTable& wt,
                                   float s_cj[4][4][4], uint32_t& err) {
    for (uint32_t jj = 0u; jj < 4u; ++jj)
        host_v2_wave_pass<CT, kGated>(jj, N, row_base, v2_nibbles_e, v2_scales_e,
                                      counts_z, glists_z, mid, out_idx, chunk_base, K, wt,
                                      s_cj, err);
}

inline uint32_t host_v2_entry_impl(const float* mid, const uint8_t* v2_nibbles_e,
                                   const uint8_t* v2_scales_e, const uint32_t* force_masks_e,
                                   const CompactRouteEntry& e, uint32_t M, uint32_t N,
                                   uint32_t K, uint32_t top_k, uint32_t num_experts,
                                   const HostWeightTable& wt, bool gated, float* slot_out) {
    const uint32_t ent_err = route_entry_error(e, M, top_k, num_experts);
    if (ent_err != kErrNone) return ent_err;
    if (e.expert_id == kNoExpert) return kErrNone;
    uint32_t C, o0, o1, o2, o3;
    entry_active_rows(e, top_k, C, o0, o1, o2, o3);
    const uint32_t out_idx[4] = {o0, o1, o2, o3};
    const uint32_t G = K / kMxfp4Block;
    std::vector<uint16_t> counts(32u, 0u);
    std::vector<uint8_t> glists(size_t(32u) * G, 0u);
    if (gated) {
        alignas(64) uint32_t masks[kMaxBlocks];
        const uint32_t berr = build_entry_masks_lists_host(
            mid, e, M, K, top_k, num_experts, force_masks_e, masks, counts.data(),
            glists.data());
        if (berr != kErrNone) return berr;
    }
    uint32_t err = kErrNone;
    for (uint32_t row0 = 0u; row0 < N; row0 += kTileRows) {
        for (uint32_t lane = 0u; lane < kLanes; ++lane) {
            const uint32_t row_base = row0 + kRowsPerLane * lane;
            if (row_base >= N) continue;
            float s_cj[4][4][4] = {};
            auto run_chunk = [&](auto ct_tag, uint32_t tbase) {
                constexpr uint32_t CT = decltype(ct_tag)::value;
                if (gated) {
                    host_v2_rowgroup_chunk<CT, true>(
                        tbase, K, N, v2_nibbles_e, v2_scales_e, counts.data(),
                        glists.data(), mid, out_idx, row_base, wt, s_cj, err);
                } else {
                    host_v2_rowgroup_chunk<CT, false>(
                        tbase, K, N, v2_nibbles_e, v2_scales_e, counts.data(),
                        glists.data(), mid, out_idx, row_base, wt, s_cj, err);
                }
            };
            if (C == 1u) {
                run_chunk(std::integral_constant<uint32_t, 1u>{}, 0u);
            } else if (C == 2u) {
                run_chunk(std::integral_constant<uint32_t, 2u>{}, 0u);
            } else if (C == 3u) {
                run_chunk(std::integral_constant<uint32_t, 2u>{}, 0u);
                run_chunk(std::integral_constant<uint32_t, 1u>{}, 2u);
            } else {
                run_chunk(std::integral_constant<uint32_t, 2u>{}, 0u);
                run_chunk(std::integral_constant<uint32_t, 2u>{}, 2u);
            }
            for (uint32_t t = 0u; t < C; ++t) {
                for (uint32_t r = 0u; r < 4u; ++r) {
                    const float c0 = s_cj[0][t][r];
                    const float c1 = s_cj[1][t][r];
                    const float c2 = s_cj[2][t][r];
                    const float c3 = s_cj[3][t][r];
                    const float d0 = v2_add(c0, c2);
                    const float d1 = v2_add(c1, c3);
                    const float ev = v2_add(d0, d1);
                    if (!is_finite_f32(ev)) err |= kErrNonFiniteCompute;
                    slot_out[size_t(out_idx[t]) * size_t(N) + size_t(row_base + r)] = ev;
                }
            }
        }
    }
    return err;
}

inline uint32_t run_w2_v2_dense_entry_host(const float* mid, const uint8_t* v2_nibbles_e,
                                           const uint8_t* v2_scales_e,
                                           const CompactRouteEntry& e, uint32_t M,
                                           uint32_t N, uint32_t K, uint32_t top_k,
                                           uint32_t num_experts, const HostWeightTable& wt,
                                           float* slot_out) {
    return host_v2_entry_impl(mid, v2_nibbles_e, v2_scales_e, nullptr, e, M, N, K, top_k,
                              num_experts, wt, false, slot_out);
}

inline uint32_t run_w2_v2_gated_entry_host(const float* mid, const uint8_t* v2_nibbles_e,
                                           const uint8_t* v2_scales_e,
                                           const uint32_t* force_masks_e,
                                           const CompactRouteEntry& e, uint32_t M,
                                           uint32_t N, uint32_t K, uint32_t top_k,
                                           uint32_t num_experts, const HostWeightTable& wt,
                                           float* slot_out) {
    return host_v2_entry_impl(mid, v2_nibbles_e, v2_scales_e, force_masks_e, e, M, N, K,
                              top_k, num_experts, wt, true, slot_out);
}

#endif  // !__HIP_DEVICE_COMPILE__

}  // namespace relu2w2
