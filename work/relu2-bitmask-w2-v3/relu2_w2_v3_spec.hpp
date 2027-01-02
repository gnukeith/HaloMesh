#pragma once
// relu2_w2_v3 specification for gfx1151 (RDNA 3.5, wave32).
//
// Lossless MXFP4 squared_relu down_proj (W2) v3:
//   * 16-byte aligned layout, identical payload byte count to native MXFP4.
//   * Dense and bitmask-gated kernels share one layout and one arithmetic
//     contract: each neuron partial chain is strict FMA over g ascending, then
//     tree reduction over 32 neurons with steps 16, 8, 4, 2, 1.
//   * No runtime dense replay branch for zero partial sums. A per-neuron
//     full-group escalation is computed offline in bitmask_build whenever an
//     input could underflow to signed zero or is non-finite. All skipped terms
//     are therefore exact signed-zero additions to a +0 accumulator.
//
// v3 layout (pure permutation of native MXFP4 bytes):
//   Row tile: 64 output rows. There are T = N/64 row tiles; N must be N%64==0.
//   Nibble block: for (group g, tile T, neuron j, half h) a 16-byte uint4
//     holds 32 nibbles for output rows 64*T + 32*h + r with r in 0..31,
//     covering the neuron at index 32*g + j. For a row index r, the nibble is
//     the low nibble of its byte when r is even and the high nibble when odd.
//     Byte offset is ((g * T + T64) * 32 + j) * 32 + 16*h.
//     Every lane loads one uint4; a lane pair (h=0,h=1) for the same neuron
//     loads the two adjacent 16-byte halves of one 32-byte aligned sector.
//     Total nibble bytes: (N/2)*K, same as native.
//   Scales: v3_scales[g*N + n], one UE8M0 byte per (group, output row).
//     For a lane owning rows 64*T + 32*h .. +31, the 32 scale bytes are
//     contiguous and 16-byte aligned (two uint4 loads).
//     Total scale bytes: N*(K/32), same as native.
//   Per-expert metadata:
//     force_masks[g] bit j is set if any output row weight of neuron 32*g+j
//       is non-finite. Force bits prevent skipping NaN/Inf products with x=0.
//     safe_min_exp_field[g*32+j] is the minimum biased FP32 exponent E
//       (normal field 1..254) that a non-zero input must have for every
//       non-zero finite product at that (g,j) to be >= 2^-100. Value 1 means
//       all normal inputs are safe; 255 means no positive normal input is
//       safe. Subnormal and non-finite inputs are always escalated.
//
// Dense/gated mapping:
//   Block = 128 threads = 4 waves:
//     wave 0: tile T0, neuron chunk 0 (j=0..15)
//     wave 1: tile T0, neuron chunk 1 (j=16..31)
//     wave 2: tile T1, neuron chunk 0
//     wave 3: tile T1, neuron chunk 1
//   Lane = half*16 + p. p selects neuron j=chunk*16+p, half selects rows
//   32*half..+31 of the 64-row tile. A wave covers 16 neurons x 64 rows.
//   Wave pair (chunk 0, chunk 1) reduces with one static 8 KiB LDS buffer:
//     s_partial[tile_slot][row][lane], bank-conflict free because adjacent
//     lanes access adjacent words. Only chunk 1 writes; chunk 0 reads and adds
//     s_p + s_{p+16} in exact tree order, then reduces p via shfl_xor 8,4,2,1.
//   Large token counts are processed one token per full pass (C passes), which
//   keeps VGPRs well below the 72-register occupancy target and reloads weights
//   per pass. The benchmark routes have C=1 and C=2 only.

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
inline constexpr uint32_t kMaxExpertId = 0xFFFEu;
inline constexpr uint16_t kNoExpert = 0xFFFFu;
inline constexpr uint32_t kLanes = 32u;
inline constexpr uint32_t kMaxBlocks = 256u;
inline constexpr uint32_t kMaxNeurons = kMaxBlocks * kMxfp4Block;
inline constexpr uint32_t kMaxGridDimYZ = 65535u;

// v3 tiling constants.
inline constexpr uint32_t kTileRows = 64u;
inline constexpr uint32_t kRowsPerLane = 32u;
inline constexpr uint32_t kTileLanes = 16u;
inline constexpr uint32_t kTileWaves = 2u;
inline constexpr uint32_t kTilesPerBlock = 2u;
inline constexpr uint32_t kBlockThreads = 128u;
inline constexpr uint32_t kBlockRows = kTileRows * kTilesPerBlock;
inline constexpr uint32_t kBuildThreads = 256u;
inline constexpr uint32_t kBuildWaves = kBuildThreads / kLanes;
inline constexpr uint32_t kBuildGroupsPerWave = 4u;

// Flash rank geometry verified against the study inventory.
inline constexpr uint32_t kFlashHiddenDim = 5632u;
inline constexpr uint32_t kFlashExpertLatent = 1536u;
inline constexpr uint32_t kFlashExpertInter = 7168u;
inline constexpr uint32_t kFlashRankNeurons[3] = {2400u, 2400u, 2368u};
inline constexpr uint32_t kFlashRankBlocks[3] = {75u, 75u, 74u};
inline constexpr uint32_t kFlashW2NibbleBytesPerNeuron = kFlashExpertLatent / 2u;
inline constexpr uint32_t kFlashW2ScaleBytesPerGroup = kFlashExpertLatent;
inline constexpr uint32_t kFlashW2BytesPerNeuronAvg =
    kFlashExpertLatent * kMxfp4BlockBytes / kMxfp4Block;

static_assert(kFlashExpertLatent % kTileRows == 0u, "N_w2 % 64");
static_assert(kFlashExpertInter % kMxfp4Block == 0u, "K_w2 % 32");
static_assert(kFlashRankNeurons[0] + kFlashRankNeurons[1] + kFlashRankNeurons[2] ==
                  kFlashExpertInter,
              "TP3 neuron shards sum to full width");
static_assert(kFlashRankNeurons[0] % kMxfp4Block == 0u &&
                  kFlashRankNeurons[1] % kMxfp4Block == 0u &&
                  kFlashRankNeurons[2] % kMxfp4Block == 0u,
              "TP3 neuron shards are 32-block aligned");
static_assert(kTileRows == 64u && kRowsPerLane == 32u, "64-row tile = 2 x 32 rows");
static_assert(kBlockThreads == kLanes * kTileWaves * kTilesPerBlock,
              "block = 4 waves = 2 tiles x 2 neuron chunks");
static_assert(kBuildThreads == kLanes * kBuildWaves, "builder block = 8 waves");
static_assert(kLanes == 32u && kTileLanes * 2u == kLanes, "wave32 layout");
static_assert(kFlashRankNeurons[0] * kFlashW2NibbleBytesPerNeuron +
                      kFlashRankBlocks[0] * kFlashW2ScaleBytesPerGroup ==
                  1958400u,
              "rank0/1 W2 shard bytes");
static_assert(kFlashRankNeurons[2] * kFlashW2NibbleBytesPerNeuron +
                      kFlashRankBlocks[2] * kFlashW2ScaleBytesPerGroup ==
                  1932288u,
              "rank2 W2 shard bytes");

inline constexpr uint32_t kErrNone = 0u;
inline constexpr uint32_t kErrInvalidDim = 1u << 0;
inline constexpr uint32_t kErrScaleNaN = 1u << 1;
inline constexpr uint32_t kErrNonFiniteInput = 1u << 2;
inline constexpr uint32_t kErrNonFiniteCompute = 1u << 3;
inline constexpr uint32_t kErrExpertOob = 1u << 4;
inline constexpr uint32_t kErrLaunchContract = 1u << 5;
inline constexpr uint32_t kErrRouteDuplicate = 1u << 6;
inline constexpr uint32_t kErrRouteTable = 1u << 7;

// ABI-compatible compact route table.
struct alignas(8) CompactRouteEntry {
    uint16_t expert_id;
    uint8_t token_mask;
    uint8_t slot_indices[4];
    uint8_t reserved;
};
static_assert(sizeof(CompactRouteEntry) == 8u, "8-byte route entry");
static_assert(alignof(CompactRouteEntry) == 8u, "8-byte route align");
static_assert(offsetof(CompactRouteEntry, token_mask) == 2u, "token_mask offset");
static_assert(offsetof(CompactRouteEntry, slot_indices) == 3u, "slots offset");
static_assert(offsetof(CompactRouteEntry, reserved) == 7u, "reserved offset");

struct alignas(8) CompactRouteTable {
    static constexpr uint32_t kEntries = kMaxCompactEntries;
    CompactRouteEntry entries[kEntries];
};
static_assert(sizeof(CompactRouteTable) == 320u, "40 x 8 B");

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
W2_HD bool is_nonfinite_bits(uint32_t u) {
    return (u & 0x7F800000u) == 0x7F800000u;
}
W2_HD bool is_nan_bits(uint32_t u) {
    return ((u & 0x7F800000u) == 0x7F800000u) && ((u & 0x007FFFFFu) != 0u);
}
W2_HD bool is_inf_bits(uint32_t u) {
    return ((u & 0x7F800000u) == 0x7F800000u) && ((u & 0x007FFFFFu) == 0u);
}
W2_HD bool is_zero_bits(uint32_t u) { return (u & 0x7FFFFFFFu) == 0u; }
W2_HD bool is_negative_zero_bits(uint32_t u) { return u == 0x80000000u; }

// Strict FP32 operations: host builds use -ffp-contract=off -fno-fast-math.
W2_HD float v3_mul(float a, float b) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __fmul_rn(a, b);
#else
    return a * b;
#endif
}

W2_HD float v3_add(float a, float b) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __fadd_rn(a, b);
#else
    return a + b;
#endif
}

W2_HD float v3_fma(float a, float b, float c) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __fmaf_rn(a, b, c);
#else
    return fmaf(a, b, c);
#endif
}

// OCP E2M1 decode preserving signed zero (canonical reference).
W2_HD float decode_e2m1_f32(uint8_t nibble) {
    const uint32_t m = nibble & 7u;
    const uint32_t mag = (m < 2u) ? (m * 0x3F000000u) : ((252u + m) << 22u);
    const uint32_t sign = uint32_t(nibble & 8u) << 28;
    return bits_to_f32(mag | sign);
}

// FTZ-immune E8M0 scale apply (canonical reference).
W2_HD float scale_f32_ftz_safe(float val, uint8_t e8m0) {
    if (e8m0 == 0xFFu) return bits_to_f32(0x7FC00000u);
    if (e8m0 == 0x00u) return v3_mul(v3_mul(val, 0x1p-64f), 0x1p-63f);
    return v3_mul(val, bits_to_f32(uint32_t(e8m0) << 23));
}

// Canonical GGML nibble canonicalization: nibble 0/8 decode to +0.
W2_HD float weight_from_panel(uint8_t nib, uint8_t s_code) {
    const float e = (nib == 8u || nib == 0u) ? 0.0f : decode_e2m1_f32(nib);
    return scale_f32_ftz_safe(e, s_code);
}

// Branchless special-scale helper: exact bits and error flags for all 4096
// (scale, nibble) pairs, including scale 0, 253, 254, 255.
W2_HD uint32_t v3_weight_bits(uint32_t nib, uint32_t sc, uint32_t& local_err) {
    const uint32_t m = nib & 7u;
    const uint32_t mag = (m < 2u) ? (m * 0x3F000000u) : ((252u + m) << 22u);
    const uint32_t sign = (m != 0u) ? ((nib & 8u) << 28u) : 0u;
    const float e = bits_to_f32(mag | sign);
    const float w_norm = v3_mul(e, bits_to_f32((sc & 0xFFu) << 23u));
    const float w_zero = v3_mul(v3_mul(e, 0x1p-64f), 0x1p-63f);
    uint32_t wb = (sc == 0u) ? f32_to_bits(w_zero) : f32_to_bits(w_norm);
    wb = (sc == 0xFFu) ? 0x7FC00000u : wb;
    local_err |= (sc == 0xFFu) ? kErrScaleNaN : 0u;
    const bool nonfinite = ((wb & 0x7F800000u) == 0x7F800000u);
    local_err |= (nonfinite && sc != 0xFFu) ? kErrNonFiniteCompute : 0u;
    return wb;
}

// Fast integer weight construction for scales in 1..252. Unit tests prove
// bit-identical output to weight_from_panel for every (scale, nibble).
W2_HD uint32_t v3_weight_fast_bits(uint32_t nib, uint32_t sc) {
    const uint32_t m = nib & 7u;
    const uint32_t sign = (m != 0u) ? ((nib & 8u) << 28u) : 0u;
    uint32_t mag;
    if (m == 0u) {
        mag = 0u;
    } else if (m == 1u) {
        mag = (sc == 1u) ? 0x00400000u : ((sc - 1u) << 23u);
    } else {
        mag = ((sc + (m >> 1) - 1u) << 23u) | ((m & 1u) << 22u);
    }
    return mag | sign;
}

// Nonzero iff any of four scale bytes is outside 1..252.
W2_HD uint32_t v3_scale_word_bad(uint32_t sw) {
    const uint32_t zero_bad = (sw - 0x01010101u) & ~sw & 0x80808080u;
    const uint32_t ge253_bad =
        (((sw & 0x7F7F7F7Fu) + 0x03030303u) & 0x80808080u) & (sw & 0x80808080u);
    return zero_bad | ge253_bad;
}

// Native GGML 16-byte block accessors (canonical reference / pack only).
W2_HD uint32_t dense_nibble_byte_index(uint32_t j) {
    return (j >> 3) * 4u + (j & 3u);
}
W2_HD uint32_t dense_nibble_shift(uint32_t j) {
    return ((j >> 2) & 1u) * 4u;
}
W2_HD uint8_t dense_block_nibble(const uint8_t block16[16], uint32_t j) {
    return uint8_t((block16[dense_nibble_byte_index(j)] >> dense_nibble_shift(j)) & 0x0Fu);
}

// v3 byte layout functions.
W2_HD constexpr uint32_t v3_row_tiles(uint32_t N) { return N / kTileRows; }
W2_HD constexpr uint32_t v3_nibble_bytes(uint32_t N, uint32_t K) {
    return (N / 2u) * K;
}
W2_HD constexpr uint32_t v3_scale_bytes(uint32_t N, uint32_t K) {
    return N * (K / kMxfp4Block);
}
W2_HD constexpr uint32_t v3_total_bytes(uint32_t N, uint32_t K) {
    return v3_nibble_bytes(N, K) + v3_scale_bytes(N, K);
}
W2_HD constexpr uint32_t dense_w2_bytes(uint32_t N, uint32_t K) {
    return N * (K / kMxfp4Block) * kMxfp4BlockBytes;
}
W2_HD size_t v3_nibble_offset(uint32_t N, uint32_t g, uint32_t tile, uint32_t j,
                              uint32_t half) {
    return (((size_t(g) * size_t(v3_row_tiles(N)) + size_t(tile)) * 32u + size_t(j)) *
                32u +
            size_t(half) * 16u);
}
W2_HD size_t v3_scale_offset(uint32_t N, uint32_t g, uint32_t n) {
    return size_t(g) * size_t(N) + size_t(n);
}
W2_HD size_t v3_scale_half_offset(uint32_t N, uint32_t g, uint32_t tile,
                                  uint32_t half) {
    return size_t(g) * size_t(N) + size_t(tile) * 64u + size_t(half) * 32u;
}
W2_HD uint8_t v3_nibble_at(const uint8_t* v3_nibbles, uint32_t N, uint32_t g,
                           uint32_t j, uint32_t n) {
    const uint32_t tile = n / kTileRows;
    const uint32_t in_tile = n % kTileRows;
    const uint32_t half = in_tile / 32u;
    const uint32_t r = in_tile % 32u;
    const size_t off = v3_nibble_offset(N, g, tile, j, half) + size_t(r >> 1);
    const uint8_t b = v3_nibbles[off];
    return (r & 1u) != 0u ? uint8_t((b >> 4) & 0x0Fu) : uint8_t(b & 0x0Fu);
}
W2_HD uint8_t v3_scale_at(const uint8_t* v3_scales, uint32_t N, uint32_t g,
                          uint32_t n) {
    return v3_scales[v3_scale_offset(N, g, n)];
}

// Tree reduction step used by dense and gated paths (host helper).
W2_HD float tree_reduce32_host(const float lanes[32]) {
    float t[32];
    for (uint32_t i = 0u; i < 32u; ++i) t[i] = lanes[i];
    for (uint32_t s = 16u; s > 0u; s >>= 1u)
        for (uint32_t j = 0u; j < s; ++j) t[j] = v3_add(t[j], t[j + s]);
    return t[0];
}

// Dimension and route validators.
W2_HD uint32_t w2_v3_dim_error(uint32_t M, uint32_t N, uint32_t K, uint32_t top_k,
                               uint32_t num_experts) {
    if (M == 0u || M > kMaxWindowTokens || N == 0u || (N % kTileRows) != 0u ||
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

W2_HD uint32_t route_entry_error(const CompactRouteEntry& e, uint32_t M,
                                 uint32_t top_k, uint32_t num_experts) {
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

// Launch validators.
W2_HD bool w2_v3_dense_bad_launch(const void* mid, const void* nibbles,
                                  const void* scales, const void* route, const void* out,
                                  const void* err_flag, uint32_t block_x,
                                  uint32_t block_y, uint32_t block_z, uint32_t grid_x,
                                  uint32_t grid_y, uint32_t grid_z, uint32_t N) {
    return block_x != kBlockThreads || block_y != 1u || block_z != 1u ||
           grid_x < ceil_div_u32(N, kBlockRows) || grid_x > kMaxGridDimYZ ||
           grid_y != 1u || grid_z == 0u || grid_z > kMaxCompactEntries ||
           !is_ptr_aligned(mid, 4u) || !is_ptr_aligned(nibbles, 16u) ||
           !is_ptr_aligned(scales, 16u) || !is_ptr_aligned(route, 8u) ||
           !is_ptr_aligned(out, 4u) ||
           (err_flag != nullptr && !is_ptr_aligned(err_flag, 4u));
}

W2_HD bool w2_v3_gated_bad_launch(const void* mid, const void* nibbles,
                                  const void* scales, const void* route,
                                  const void* counts, const void* glists,
                                  const void* out, const void* err_flag, uint32_t block_x,
                                  uint32_t block_y, uint32_t block_z, uint32_t grid_x,
                                  uint32_t grid_y, uint32_t grid_z, uint32_t N) {
    return block_x != kBlockThreads || block_y != 1u || block_z != 1u ||
           grid_x < ceil_div_u32(N, kBlockRows) || grid_x > kMaxGridDimYZ ||
           grid_y != 1u || grid_z == 0u || grid_z > kMaxCompactEntries ||
           !is_ptr_aligned(mid, 4u) || !is_ptr_aligned(nibbles, 16u) ||
           !is_ptr_aligned(scales, 16u) || !is_ptr_aligned(route, 8u) ||
           !is_ptr_aligned(counts, 2u) || glists == nullptr ||
           !is_ptr_aligned(out, 4u) ||
           (err_flag != nullptr && !is_ptr_aligned(err_flag, 4u));
}

W2_HD bool bitmask_build_v3_bad_launch(const void* mid, const void* force_masks,
                                       const void* safe_min_exp, const void* route,
                                       const void* masks, const void* counts,
                                       const void* glists, const void* err_flag,
                                       uint32_t block_x, uint32_t block_y,
                                       uint32_t block_z, uint32_t grid_x,
                                       uint32_t grid_y, uint32_t grid_z, uint32_t U) {
    return block_x != kBuildThreads || block_y != 1u || block_z != 1u ||
           grid_x < U || grid_x > kMaxGridDimYZ || grid_y != 1u || grid_z != 1u ||
           !is_ptr_aligned(mid, 16u) || !is_ptr_aligned(force_masks, 4u) ||
           safe_min_exp == nullptr || !is_ptr_aligned(route, 8u) ||
           !is_ptr_aligned(masks, 4u) || !is_ptr_aligned(counts, 2u) ||
           glists == nullptr ||
           (err_flag != nullptr && !is_ptr_aligned(err_flag, 4u));
}

// Packed-layout pointer validator.
W2_HD uint32_t v3_packed_layout_error(uint32_t N, uint32_t K, const void* nibbles,
                                      const void* scales, const void* force_masks,
                                      const void* safe_min_exp) {
    if (N == 0u || (N % kTileRows) != 0u || K == 0u || (K % kMxfp4Block) != 0u ||
        K > kMaxNeurons)
        return kErrInvalidDim;
    if (nibbles == nullptr || scales == nullptr || force_masks == nullptr ||
        safe_min_exp == nullptr)
        return kErrLaunchContract;
    if (!is_ptr_aligned(nibbles, 16u) || !is_ptr_aligned(scales, 16u) ||
        !is_ptr_aligned(force_masks, 4u))
        return kErrLaunchContract;
    return kErrNone;
}

#if !defined(__HIP_DEVICE_COMPILE__)

inline constexpr uint32_t kSafeExpNone = 255u;
inline constexpr uint32_t kUnderflowProductFloorNeg100 = 100u;

struct HostWeightTable {
    float v[256][16];
};

inline void fill_host_weight_table(HostWeightTable& t) {
    for (uint32_t sc = 0u; sc < 256u; ++sc)
        for (uint32_t nib = 0u; nib < 16u; ++nib)
            t.v[sc][nib] = weight_from_panel(uint8_t(nib), uint8_t(sc));
}

// Floor(log2(|f|)) for a non-zero finite FP32 bit pattern.
inline int f32_floor_log2_nonzero_bits(uint32_t abs_bits) {
    const uint32_t e = (abs_bits >> 23) & 0xFFu;
    if (e != 0u) return int(e) - 127;
    const uint32_t mant = abs_bits & 0x007FFFFFu;
    const int top = 31 - __builtin_clz(mant);
    return top - 149;
}

inline uint8_t safe_min_exp_field_from_floor_log2(int weight_floor_log2) {
    const int min_field = 27 - weight_floor_log2;
    if (min_field <= 1) return 1u;
    if (min_field >= 255) return uint8_t(kSafeExpNone);
    return uint8_t(min_field);
}

// Lossless native MXFP4 -> v3 layout packer for one expert.
// Returns kErrNone or an error bit mask. safe_min_exp_field has G*32 bytes.
inline uint32_t pack_w2_v3_layout(const uint8_t* dense_scales,
                                  const uint8_t* dense_nibbles, uint32_t N, uint32_t K,
                                  uint8_t* v3_nibbles, uint8_t* v3_scales,
                                  uint32_t* force_masks, uint8_t* safe_min_exp_field) {
    const uint32_t dim_err = v3_packed_layout_error(
        N, K, v3_nibbles, v3_scales, force_masks, safe_min_exp_field);
    if (dim_err != kErrNone) return dim_err;
    if (dense_scales == nullptr || dense_nibbles == nullptr) return kErrLaunchContract;
    const uint32_t G = K / kMxfp4Block;
    const size_t nib_bytes = v3_nibble_bytes(N, K);
    for (size_t i = 0; i < nib_bytes; ++i) v3_nibbles[i] = 0u;

    HostWeightTable wt;
    fill_host_weight_table(wt);
    for (uint32_t g = 0u; g < G; ++g) {
        force_masks[g] = 0u;
        for (uint32_t j = 0u; j < 32u; ++j)
            safe_min_exp_field[g * 32u + j] = 1u;
    }

    for (uint32_t n = 0u; n < N; ++n) {
        const uint32_t tile = n / kTileRows;
        const uint32_t in_tile = n % kTileRows;
        const uint32_t half = in_tile / 32u;
        const uint32_t r = in_tile % 32u;
        const uint32_t rshift = (r & 1u) * 4u;
        const uint32_t rbyte = r >> 1;
        for (uint32_t g = 0u; g < G; ++g) {
            v3_scales[v3_scale_offset(N, g, n)] = dense_scales[size_t(n) * G + g];
            const uint8_t sc = dense_scales[size_t(n) * G + g];
            const uint8_t* blk = dense_nibbles + (size_t(n) * G + g) * 16u;
            uint32_t force_word = force_masks[g];
            for (uint32_t j = 0u; j < 32u; ++j) {
                const uint8_t nib = dense_block_nibble(blk, j);
                const size_t off =
                    v3_nibble_offset(N, g, tile, j, half) + size_t(rbyte);
                v3_nibbles[off] = uint8_t(uint32_t(v3_nibbles[off]) |
                                          (uint32_t(nib) << rshift));
                const float w = wt.v[sc][nib];
                const uint32_t wb = f32_to_bits(w);
                uint8_t* safe = safe_min_exp_field + g * 32u + j;
                if (is_nonfinite_bits(wb)) {
                    force_word |= (1u << j);
                } else if (!is_zero_bits(wb)) {
                    const uint8_t field =
                        safe_min_exp_field_from_floor_log2(
                            f32_floor_log2_nonzero_bits(wb & 0x7FFFFFFFu));
                    if (field > *safe) *safe = field;
                }
            }
            force_masks[g] = force_word;
        }
    }
    return kErrNone;
}

// Host simulation of the bitmask builder, including the underflow/NaN guard.
inline uint32_t build_entry_masks_lists_host(
    const float* mid, const CompactRouteEntry& e, uint32_t M, uint32_t K,
    uint32_t top_k, uint32_t num_experts, const uint32_t* force_mask,
    const uint8_t* safe_min_exp_e, uint32_t* masks_out, uint16_t* counts_out,
    uint8_t* glists_out) {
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
    uint32_t unsafe_mask = 0u;
    for (uint32_t g = 0u; g < G; ++g) {
        uint32_t word = (force_mask != nullptr) ? force_mask[g] : 0u;
        for (uint32_t j = 0u; j < 32u; ++j) {
            const uint32_t k = (g << 5) + j;
            const uint32_t safe_field =
                (safe_min_exp_e != nullptr) ? uint32_t(safe_min_exp_e[g * 32u + j]) : 1u;
            bool act = ((word >> j) & 1u) != 0u;
            bool unsafe = false;
            for (uint32_t t = 0u; t < C; ++t) {
                const uint32_t bits = f32_to_bits(mid[size_t(rows[t]) * K + k]);
                if (is_zero_bits(bits)) continue;
                act = true;
                const uint32_t exp_field = (bits >> 23) & 0xFFu;
                if (exp_field == 0u || exp_field == 255u || exp_field < safe_field)
                    unsafe = true;
            }
            if (act) word |= (1u << j);
            if (unsafe) unsafe_mask |= (1u << j);
        }
        masks_out[g] = word;
    }
    if (unsafe_mask != 0u)
        for (uint32_t g = 0u; g < G; ++g) masks_out[g] |= unsafe_mask;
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

// Canonical CPU reference for one entry, operating on native dense MXFP4.
inline uint32_t run_w2_v3_canonical_dense_entry_host(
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
            const uint8_t* blk = dense_nibbles_e + (size_t(n) * G + g) * 16u;
            for (uint32_t j = 0u; j < kMxfp4Block; ++j) {
                const uint8_t nib = dense_block_nibble(blk, j);
                const float w = wt.v[sc][nib];
                const uint32_t wb = f32_to_bits(w);
                if (sc == 0xFFu) err |= kErrScaleNaN;
                if (sc != 0xFFu && is_nonfinite_bits(wb)) err |= kErrNonFiniteCompute;
                const uint32_t kcol = (g << 5) + j;
                for (uint32_t t = 0u; t < C; ++t) {
                    const float x = mid[size_t(out_idx[t]) * K + kcol];
                    if (!is_finite_f32(x)) err |= kErrNonFiniteInput;
                    lanes[t][j] = v3_fma(w, x, lanes[t][j]);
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

inline float host_table_weight(const HostWeightTable& wt, uint32_t nib, uint32_t sc,
                               uint32_t& err) {
    const float w = wt.v[sc][nib];
    if (sc == 0xFFu) err |= kErrScaleNaN;
    if (sc != 0xFFu && !is_finite_f32(w)) err |= kErrNonFiniteCompute;
    return w;
}

// Host reference reading the packed v3 layout (dense path).
inline uint32_t run_w2_v3_packed_dense_entry_host(
    const float* mid, const uint8_t* v3_nibbles_e, const uint8_t* v3_scales_e,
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
            const uint8_t sc = v3_scale_at(v3_scales_e, N, g, n);
            for (uint32_t j = 0u; j < kMxfp4Block; ++j) {
                const uint8_t nib = v3_nibble_at(v3_nibbles_e, N, g, j, n);
                const float w = host_table_weight(wt, nib, sc, err);
                const uint32_t kcol = (g << 5) + j;
                for (uint32_t t = 0u; t < C; ++t) {
                    const float x = mid[size_t(out_idx[t]) * K + kcol];
                    if (!is_finite_f32(x)) err |= kErrNonFiniteInput;
                    lanes[t][j] = v3_fma(w, x, lanes[t][j]);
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

// Host gated reference using the builder masks/lists and packed v3 layout.
inline uint32_t run_w2_v3_gated_entry_host(
    const float* mid, const uint8_t* v3_nibbles_e, const uint8_t* v3_scales_e,
    const uint32_t* force_masks_e, const uint8_t* safe_min_exp_e,
    const CompactRouteEntry& e, uint32_t M, uint32_t N, uint32_t K, uint32_t top_k,
    uint32_t num_experts, const HostWeightTable& wt, float* slot_out) {
    const uint32_t ent_err = route_entry_error(e, M, top_k, num_experts);
    if (ent_err != kErrNone) return ent_err;
    if (e.expert_id == kNoExpert) return kErrNone;
    uint32_t C, o0, o1, o2, o3;
    entry_active_rows(e, top_k, C, o0, o1, o2, o3);
    const uint32_t out_idx[4] = {o0, o1, o2, o3};
    const uint32_t G = K / kMxfp4Block;
    std::vector<uint32_t> masks(size_t(G), 0u);
    std::vector<uint16_t> counts(32u, 0u);
    std::vector<uint8_t> glists(size_t(32u) * G, 0u);
    const uint32_t berr = build_entry_masks_lists_host(
        mid, e, M, K, top_k, num_experts, force_masks_e, safe_min_exp_e, masks.data(),
        counts.data(), glists.data());
    if (berr != kErrNone) return berr;
    uint32_t err = kErrNone;
    for (uint32_t n = 0u; n < N; ++n) {
        for (uint32_t pass = 0u; pass < C; ++pass) {
            const uint32_t row_t = out_idx[pass];
            alignas(32) float lanes[32] = {};
            for (uint32_t j = 0u; j < 32u; ++j) {
                float acc = 0.0f;
                const uint32_t cnt = uint32_t(counts[j]);
                const uint8_t* list = glists.data() + size_t(j) * G;
                for (uint32_t i = 0u; i < cnt; ++i) {
                    const uint32_t g = uint32_t(list[i]);
                    const uint8_t sc = v3_scale_at(v3_scales_e, N, g, n);
                    const uint8_t nib = v3_nibble_at(v3_nibbles_e, N, g, j, n);
                    const float w = host_table_weight(wt, nib, sc, err);
                    const float x = mid[size_t(row_t) * K + ((g << 5) + j)];
                    if (!is_finite_f32(x)) err |= kErrNonFiniteInput;
                    acc = v3_fma(w, x, acc);
                }
                lanes[j] = acc;
            }
            const float total = tree_reduce32_host(lanes);
            if (!is_finite_f32(total)) err |= kErrNonFiniteCompute;
            slot_out[size_t(row_t) * N + n] = total;
        }
    }
    return err;
}

#endif  // !__HIP_DEVICE_COMPILE__

}  // namespace relu2w2
