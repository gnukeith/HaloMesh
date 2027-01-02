#pragma once
// Bitmask-gated neuron-major transposed MXFP4 down_proj (W2) specification.
//
// Target: gfx1151 (RDNA 3.5, wave32), M <= 4 verify-window tokens, top_k <= 10,
// F32 activations/mid/slot_partial, packed MXFP4 (U8 E2M1 + per-32 E8M0, GGML
// split-half nibble order). 100% Tier-0 lossless: zero weight/precision change.
//
// Verified Mistral 5 Flash 422B (NemoChonk-Flash-422B-A24B-Preview) squared_relu W2
// geometry (parallel-draft-frontier/REPORT.md + flash-3rank-ledger/ledger.py):
//   residual hidden_dim          = 5632  (attention/trunk width, NOT W2 output width)
//   expert_hidden_dim (neurons)  = 7168 = 224 * 32   (full-cluster K_w2)
//   expert_latent_dim (N_w2)     = 1536 = 48 * 32    (down_proj output rows)
//   TP3 block-aligned neuron shard = 2400 / 2400 / 2368 (75 / 75 / 74 K-blocks)
//   W2 bytes/expert (cluster)    = 1536 * 224 * 17 = 7168 * 816 = 5,849,088 B
//                                  (exactly 50% of the 11,698,176 B MXFP4 expert)
//   W2 bytes/expert/rank (TP3)   = 1,958,400 / 1,958,400 / 1,932,288 B
//   per-neuron average           = 816 B = 768 B nibble column + 48 B scale share
//
// Exact bit-preserving neuron-major transposition (byte-total identical to dense):
//   dense MXFP4:      W2[n][k] = weight_from_panel(nibble[n][k/32][k%32],
//                                                  scale[n][k/32])
//   neuron-major:
//     nm_nibbles[k * (N/2) + (n >> 1)]   low nibble = even n, high nibble = odd n
//     nm_scales[(k / 32) * N + n]        E8M0 scale (shared by 32 neurons of group)
//   An active neuron k reads its contiguous nibble column (N/2 = 768 B) plus its
//   K-block group's scale tile (N = 1536 B, shared by the 32 neurons in k/32).
//
// Arithmetic contract (bit-exact with LD-AA1 / zeroscan dense W2):
//   * lane j owns k = j + 32*g, strict FMA over g ascending;
//   * residue reduction tree order 16, 8, 4, 2, 1 with strict adds;
//   * a neuron is skipped only when its offline force_mask bit is clear (all N
//     weights finite) and mid[row_t*K + k] == 0.0f for every active token t of the
//     compact entry (NaN != 0.0f keeps non-finite activations active);
//   * for finite weights and an accumulator reachable from +0.0f under RN,
//     FMA(w, +/-0.0f, acc) leaves acc bit-identical, so skipping is exact for every
//     nonzero leaf sum; zero leaf sums replay the dense g-order to keep signed-zero
//     underflow corners bit-identical to the dense lane chain.
// No FP64 anywhere. Device compilation never includes the host emulation block.

#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if !defined(__HIP_DEVICE_COMPILE__)
#include <vector>
#endif

#if defined(__HIPCC__) || defined(__HIP__) || defined(__HIP_DEVICE_COMPILE__)
#define W2_HD __host__ __device__ __forceinline__
#else
#define W2_HD inline
#endif

namespace relu2w2 {

inline constexpr uint32_t kMxfp4Block = 32u;
inline constexpr uint32_t kMxfp4BlockBytes = 17u;
inline constexpr uint32_t kSwizzleTileN = 16u;
inline constexpr uint32_t kTopK = 10u;
inline constexpr uint32_t kMaxWindowTokens = 4u;
inline constexpr uint32_t kMaxCompactEntries = 40u;
inline constexpr uint32_t kMaxExpertId = 0xFFFEu;  // 0xFFFF reserved sentinel
inline constexpr uint16_t kNoExpert = 0xFFFFu;
inline constexpr uint32_t kLanes = 32u;
inline constexpr uint32_t kMaxBlocks = 256u;  // K <= 8192; g index fits uint8
inline constexpr uint32_t kMaxNeurons = kMaxBlocks * kMxfp4Block;
inline constexpr uint32_t kMaxGridDimYZ = 65535u;

// Verified Flash 422B W2 geometry (see header comment).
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
static_assert(kFlashExpertLatent * (kFlashExpertInter / kMxfp4Block) * kMxfp4BlockBytes ==
                  kFlashW2ExpertBytesFull,
              "dense and neuron-major total bytes agree");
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

struct alignas(16) SwizzlePanel16 {
    uint8_t scales[kSwizzleTileN];
    uint8_t data[kSwizzleTileN][kMxfp4Block / 2u];
};
static_assert(sizeof(SwizzlePanel16) == 272u, "16 scales + 16x16 packed MXFP4 bytes");
static_assert(alignof(SwizzlePanel16) == 16u, "SwizzlePanel16 must stay 16-B aligned");
static_assert(offsetof(SwizzlePanel16, scales) == 0u, "scales offset");
static_assert(offsetof(SwizzlePanel16, data) == 16u, "data offset");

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

// Strict noncontracted FP32 ops. On gfx11 devices the inline-asm branch is used
// when __GFX11__ is provided; ROCm 7.2 clang defines no __GFX11__ macro, so the
// device fallback uses the noncontracting HIP RN intrinsics (__fadd_rn / __fmul_rn
// / __fmaf_rn) instead of a volatile local (which could allocate scratch).
W2_HD float strict_f32_mul(float a, float b) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    float out;
    asm("v_mul_f32 %0, %1, %2" : "=v"(out) : "v"(a), "v"(b));
    return out;
#elif defined(__HIP_DEVICE_COMPILE__)
    return __fmul_rn(a, b);
#else
    volatile float p = a * b;
    return p;
#endif
}

W2_HD float strict_f32_add(float a, float b) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    float out;
    asm("v_add_f32 %0, %1, %2" : "=v"(out) : "v"(a), "v"(b));
    return out;
#elif defined(__HIP_DEVICE_COMPILE__)
    return __fadd_rn(a, b);
#else
    volatile float s = a + b;
    return s;
#endif
}

W2_HD float strict_f32_fma(float a, float b, float c) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    float out;
    asm("v_fma_f32 %0, %1, %2, %3" : "=v"(out) : "v"(a), "v"(b), "v"(c));
    return out;
#elif defined(__HIP_DEVICE_COMPILE__)
    return __fmaf_rn(a, b, c);
#else
    return fmaf(a, b, c);
#endif
}

// OCP E2M1 decode preserving signed zero.
W2_HD float decode_e2m1_f32(uint8_t nibble) {
    const uint32_t m = nibble & 7u;
    const uint32_t mag = (m < 2u) ? (m * 0x3F000000u) : ((252u + m) << 22);
    const uint32_t sign = uint32_t(nibble & 8u) << 28;
    return bits_to_f32(mag | sign);
}

// FTZ-immune E8M0 scale apply.
W2_HD float scale_f32_ftz_safe(float val, uint8_t e8m0) {
    if (e8m0 == 0xFFu) return bits_to_f32(0x7FC00000u);
    if (e8m0 == 0x00u) return (val * 0x1p-64f) * 0x1p-63f;
    return val * bits_to_f32(uint32_t(e8m0) << 23);
}

// GGML split-half nibble canonicalization: nibble 0/8 decode to +0.
W2_HD float weight_from_panel(uint8_t nib, uint8_t s_code) {
    const float e = (nib == 8u || nib == 0u) ? 0.0f : decode_e2m1_f32(nib);
    return scale_f32_ftz_safe(e, s_code);
}

// Dense 16-B block nibble layout: byte 4*(j>>3)+(j&3), half ((j>>2)&1).
W2_HD uint32_t dense_nibble_byte_index(uint32_t j) {
    return (j >> 3) * 4u + (j & 3u);
}
W2_HD uint32_t dense_nibble_shift(uint32_t j) {
    return ((j >> 2) & 1u) * 4u;
}
W2_HD uint8_t dense_block_nibble(const uint8_t block16[16], uint32_t j) {
    return uint8_t((block16[dense_nibble_byte_index(j)] >> dense_nibble_shift(j)) & 0x0Fu);
}

// Neuron-major nibble load: low nibble = even n, high nibble = odd n.
W2_HD uint8_t nm_nibble(const uint8_t* nm_nibbles, uint32_t N, uint32_t k,
                             uint32_t n) {
    const size_t idx = size_t(k) * size_t(N >> 1) + size_t(n >> 1);
    const uint8_t b = nm_nibbles[idx];
    return (n & 1u) != 0u ? uint8_t((b >> 4) & 0x0Fu) : uint8_t(b & 0x0Fu);
}

W2_HD uint32_t lane_nibble_word(uint32_t word, uint32_t j) {
    const uint32_t e = j & 7u;
    const uint32_t byte = (word >> (8u * (e & 3u))) & 0xFFu;
    return (byte >> ((e >> 2) * 4u)) & 0x0Fu;
}

W2_HD uint32_t load_panel_word_for_lane(const uint8_t row[16], uint32_t lane) {
    const uint8_t* src = row + ((lane >> 3) << 2);
    const void* aligned_src = __builtin_assume_aligned(src, 4);
    uint32_t word = 0u;
    __builtin_memcpy(&word, aligned_src, sizeof(word));
    return word;
}

// Byte-size helpers (dense and neuron-major totals are byte-identical).
W2_HD constexpr uint32_t nm_nibble_bytes(uint32_t N, uint32_t K) {
    return (N / 2u) * K;
}
W2_HD constexpr uint32_t nm_scale_bytes(uint32_t N, uint32_t K) {
    return N * (K / kMxfp4Block);
}
W2_HD constexpr uint32_t nm_total_bytes(uint32_t N, uint32_t K) {
    return nm_nibble_bytes(N, K) + nm_scale_bytes(N, K);
}
W2_HD constexpr uint32_t dense_w2_bytes(uint32_t N, uint32_t K) {
    return N * (K / kMxfp4Block) * kMxfp4BlockBytes;
}

#if defined(__HIPCC__) || defined(__HIP__) || defined(__HIP_DEVICE_COMPILE__)
template <uint32_t Mask>
W2_HD uint32_t wave32_xor_u32(uint32_t u) {
    static_assert(Mask == 1u || Mask == 2u || Mask == 4u || Mask == 8u || Mask == 16u);
    // Standard HIP wave32 shuffle (__builtin_amdgcn_ds_bpermute under the hood on
    // AMDGPU); width is pinned to 32 so wave64 builds cannot corrupt the tree.
    return __shfl_xor(u, int(Mask), 32);
}

template <uint32_t Mask>
W2_HD float wave32_xor_f32(float v) {
    return bits_to_f32(wave32_xor_u32<Mask>(f32_to_bits(v)));
}

// Exact 32-lane residue reduction order: 16, 8, 4, 2, 1.
W2_HD float tree_reduce32_wave(float v) {
    v = strict_f32_add(v, wave32_xor_f32<16u>(v));
    v = strict_f32_add(v, wave32_xor_f32<8u>(v));
    v = strict_f32_add(v, wave32_xor_f32<4u>(v));
    v = strict_f32_add(v, wave32_xor_f32<2u>(v));
    v = strict_f32_add(v, wave32_xor_f32<1u>(v));
    return v;
}

W2_HD uint32_t wave32_or_reduce32(uint32_t u) {
    u |= wave32_xor_u32<16u>(u);
    u |= wave32_xor_u32<8u>(u);
    u |= wave32_xor_u32<4u>(u);
    u |= wave32_xor_u32<2u>(u);
    u |= wave32_xor_u32<1u>(u);
    return u;
}
#endif

#if !defined(__HIP_DEVICE_COMPILE__)
inline float tree_reduce32_host(const float lanes[32]) {
    float t[32];
    for (uint32_t i = 0u; i < 32u; ++i) t[i] = lanes[i];
    for (uint32_t s = 16u; s > 0u; s >>= 1u)
        for (uint32_t j = 0u; j < s; ++j) t[j] = strict_f32_add(t[j], t[j + s]);
    return t[0];
}
#endif

// ---------------------------------------------------------------------------
// Dimension and route-table validators.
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

W2_HD uint32_t compact_dim_error(uint32_t M, uint32_t top_k,
                                      uint32_t num_experts) {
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

W2_HD uint32_t compact_route_table_impl(const int32_t* ids, uint32_t M,
                                             uint32_t top_k, uint32_t num_experts,
                                             CompactRouteTable* table, uint32_t* out_U) {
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

// Launch validators (shared by host tests and kernels).
W2_HD bool w2_dense_bad_launch(const void* mid, const void* panels,
                                    const void* route, const void* out,
                                    const void* err_flag, uint32_t block_x,
                                    uint32_t block_y, uint32_t block_z, uint32_t grid_x,
                                    uint32_t grid_y, uint32_t grid_z, uint32_t N) {
    return block_x != 128u || block_y != 1u || block_z != 1u ||
           grid_x < ceil_div_u32(N, 4u) || grid_x > kMaxGridDimYZ || grid_y != 1u ||
           grid_z == 0u || grid_z > kMaxCompactEntries ||
           !is_ptr_aligned(mid, 4u) || !is_ptr_aligned(panels, 16u) ||
           !is_ptr_aligned(route, 8u) || !is_ptr_aligned(out, 4u) ||
           (err_flag != nullptr && !is_ptr_aligned(err_flag, 4u));
}

W2_HD bool w2_gated_bad_launch(const void* mid, const void* nibbles,
                                    const void* scales, const void* route,
                                    const void* counts, const void* glists,
                                    const void* out, const void* err_flag,
                                    uint32_t block_x, uint32_t block_y, uint32_t block_z,
                                    uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                                    uint32_t N) {
    return block_x != 128u || block_y != 1u || block_z != 1u ||
           grid_x < ceil_div_u32(N, 128u) || grid_x > kMaxGridDimYZ || grid_y != 1u ||
           grid_z == 0u || grid_z > kMaxCompactEntries ||
           !is_ptr_aligned(mid, 4u) || nibbles == nullptr || scales == nullptr ||
           !is_ptr_aligned(route, 8u) || !is_ptr_aligned(counts, 2u) ||
           glists == nullptr || !is_ptr_aligned(out, 4u) ||
           (err_flag != nullptr && !is_ptr_aligned(err_flag, 4u));
}

W2_HD bool bitmask_build_bad_launch(const void* mid, const void* force_masks,
                                         const void* route, const void* masks,
                                         const void* counts, const void* glists,
                                         const void* err_flag, uint32_t block_x,
                                         uint32_t block_y, uint32_t block_z,
                                         uint32_t grid_x, uint32_t grid_y,
                                         uint32_t grid_z, uint32_t U) {
    return block_x != 128u || block_y != 1u || block_z != 1u ||
           grid_x < ceil_div_u32(U, 4u) || grid_x > kMaxGridDimYZ || grid_y != 1u ||
           grid_z != 1u || !is_ptr_aligned(mid, 4u) ||
           !is_ptr_aligned(force_masks, 4u) || !is_ptr_aligned(route, 8u) ||
           !is_ptr_aligned(masks, 4u) || !is_ptr_aligned(counts, 2u) ||
           glists == nullptr ||
           (err_flag != nullptr && !is_ptr_aligned(err_flag, 4u));
}

// ---------------------------------------------------------------------------
// Offline exact transposition (host-only; excluded from device compilation).
// ---------------------------------------------------------------------------
#if !defined(__HIP_DEVICE_COMPILE__)

// Convert canonical row-major MXFP4 (scales[N*G], nibbles[N*G*16] in the 16-B
// GGML split-half block encoding) into neuron-major layout. Total bytes are
// identical; force_masks[g] records neurons whose column contains any non-finite
// weight (E8M0 0xFF NaN or E8M0 0xFE nibble-7 +/-Inf) so the runtime never skips
// them even when mid == 0.
inline void pack_w2_neuron_major(const uint8_t* dense_scales,
                                 const uint8_t* dense_nibbles, uint32_t N, uint32_t K,
                                 uint8_t* nm_nibbles, uint8_t* nm_scales,
                                 uint32_t* force_masks) {
    const uint32_t G = K / kMxfp4Block;
    const uint32_t N2 = N >> 1;
    for (size_t i = 0; i < size_t(K) * N2; ++i) nm_nibbles[i] = 0u;
    for (uint32_t g = 0u; g < G; ++g) force_masks[g] = 0u;
    for (uint32_t n0 = 0u; n0 < N; n0 += kMxfp4Block) {
        for (uint32_t n = n0; n < n0 + kMxfp4Block; ++n) {
            for (uint32_t g = 0u; g < G; ++g) {
                nm_scales[size_t(g) * N + n] = dense_scales[size_t(n) * G + g];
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
                        tile[j][r >> 1] = uint8_t(tile[j][r >> 1] | uint8_t(q << 4));
                    if (!is_finite_f32(weight_from_panel(q, sc))) fm |= (1u << j);
                }
            }
            force_masks[g] |= fm;
            for (uint32_t j = 0u; j < kMxfp4Block; ++j) {
                const uint32_t k = (g << 5) + j;
                std::memcpy(nm_nibbles + size_t(k) * N2 + (n0 >> 1), tile[j],
                            kMxfp4Block / 2u);
            }
        }
    }
}

// Pack canonical dense arrays into SwizzlePanel16 layout (tile*G + g).
inline void pack_dense_panels(const uint8_t* dense_scales, const uint8_t* dense_nibbles,
                              uint32_t N, uint32_t K, SwizzlePanel16* panels) {
    const uint32_t G = K / kMxfp4Block;
    const uint32_t tiles = N / kSwizzleTileN;
    for (uint32_t t = 0u; t < tiles; ++t) {
        for (uint32_t g = 0u; g < G; ++g) {
            SwizzlePanel16& panel = panels[size_t(t) * G + g];
            for (uint32_t r = 0u; r < kSwizzleTileN; ++r) {
                const uint32_t n = t * kSwizzleTileN + r;
                panel.scales[r] = dense_scales[size_t(n) * G + g];
                std::memcpy(panel.data[r], dense_nibbles + (size_t(n) * G + g) * 16u,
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

// Host reference for the 1-wave bitmask/list builder. Returns route_entry_error
// on bad entries; writes masks[G], counts[32], glists[32*G] for this entry.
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
    const uint32_t mask = uint32_t(e.token_mask);
    uint32_t rows[4] = {0u, 0u, 0u, 0u};
    uint32_t c = 0u;
    for (uint32_t m = 0u; m < M; ++m) {
        if ((mask & (1u << m)) != 0u) {
            rows[c] = m * top_k + uint32_t(e.slot_indices[m]);
            ++c;
        }
    }
    for (uint32_t g = 0u; g < G; ++g) {
        uint32_t word = (force_mask != nullptr) ? force_mask[g] : 0u;
        for (uint32_t j = 0u; j < kMxfp4Block; ++j) {
            const uint32_t k = (g << 5) + j;
            bool act = ((word >> j) & 1u) != 0u;
            for (uint32_t t = 0u; t < c; ++t) {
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

// ---------------------------------------------------------------------------
// Shared leaf / accumulator helpers (compiled both host and device).
// ---------------------------------------------------------------------------
struct Acc4 {
    float v0;
    float v1;
    float v2;
    float v3;
};

W2_HD Acc4 acc_zero() { return Acc4{0.0f, 0.0f, 0.0f, 0.0f}; }

template <uint32_t C>
W2_HD Acc4 acc_add(Acc4 a, Acc4 b) {
    Acc4 r = acc_zero();
    r.v0 = strict_f32_add(a.v0, b.v0);
    if constexpr (C >= 2u) r.v1 = strict_f32_add(a.v1, b.v1);
    if constexpr (C >= 3u) r.v2 = strict_f32_add(a.v2, b.v2);
    if constexpr (C >= 4u) r.v3 = strict_f32_add(a.v3, b.v3);
    return r;
}

template <uint32_t C>
W2_HD void w2_leaf_step(uint32_t g, uint32_t j, uint32_t n, uint32_t N,
                             const uint8_t* nm_nibbles, const uint8_t* nm_scales,
                             const float* m0, const float* m1, const float* m2,
                             const float* m3, Acc4& acc, uint32_t& local_err) {
    (void)m1;
    (void)m2;
    (void)m3;
    const uint32_t k = (g << 5) + j;
    const uint8_t nib = nm_nibble(nm_nibbles, N, k, n);
    const uint8_t sc = nm_scales[size_t(g) * N + n];
    if (sc == 0xFFu) local_err |= kErrScaleNaN;
    const float w = weight_from_panel(nib, sc);
    if (sc != 0xFFu && !is_finite_f32(w)) local_err |= kErrNonFiniteCompute;
    {
        const float x = m0[k];
        if (!is_finite_f32(x)) local_err |= kErrNonFiniteInput;
        acc.v0 = strict_f32_fma(w, x, acc.v0);
    }
    if constexpr (C >= 2u) {
        const float x = m1[k];
        if (!is_finite_f32(x)) local_err |= kErrNonFiniteInput;
        acc.v1 = strict_f32_fma(w, x, acc.v1);
    }
    if constexpr (C >= 3u) {
        const float x = m2[k];
        if (!is_finite_f32(x)) local_err |= kErrNonFiniteInput;
        acc.v2 = strict_f32_fma(w, x, acc.v2);
    }
    if constexpr (C >= 4u) {
        const float x = m3[k];
        if (!is_finite_f32(x)) local_err |= kErrNonFiniteInput;
        acc.v3 = strict_f32_fma(w, x, acc.v3);
    }
}

template <uint32_t C>
W2_HD Acc4 w2_leaf_active(uint32_t j, uint32_t n, uint32_t N, uint32_t count,
                               const uint8_t* g_list, const uint8_t* nm_nibbles,
                               const uint8_t* nm_scales, const float* m0,
                               const float* m1, const float* m2, const float* m3,
                               uint32_t& local_err) {
    Acc4 acc = acc_zero();
    for (uint32_t i = 0u; i < count; ++i) {
        const uint32_t g = uint32_t(g_list[i]);
        w2_leaf_step<C>(g, j, n, N, nm_nibbles, nm_scales, m0, m1, m2, m3, acc,
                        local_err);
    }
    return acc;
}

template <uint32_t C>
W2_HD Acc4 w2_leaf_dense(uint32_t j, uint32_t n, uint32_t N, uint32_t G,
                              const uint8_t* nm_nibbles, const uint8_t* nm_scales,
                              const float* m0, const float* m1, const float* m2,
                              const float* m3, uint32_t& local_err) {
    Acc4 acc = acc_zero();
    for (uint32_t g = 0u; g < G; ++g) {
        w2_leaf_step<C>(g, j, n, N, nm_nibbles, nm_scales, m0, m1, m2, m3, acc,
                        local_err);
    }
    return acc;
}

// Signed-zero exactness guard: a zero leaf sum can only diverge from dense when
// some active neuron carried a nonzero x for that token (finite nonzero products
// are the only source of -0.0 / cancellation); skipped terms are bitwise no-ops
// for any nonzero or +0.0 accumulator.
template <uint32_t C>
W2_HD bool w2_leaf_needs_dense_replay(Acc4 acc, uint32_t j, uint32_t count,
                                           const uint8_t* g_list, const float* m0,
                                           const float* m1, const float* m2,
                                           const float* m3) {
    (void)m1;
    (void)m2;
    (void)m3;
    if (count == 0u) return false;
    if ((f32_to_bits(acc.v0) & 0x7FFFFFFFu) == 0u) {
        for (uint32_t i = 0u; i < count; ++i)
            if (m0[(uint32_t(g_list[i]) << 5) + j] != 0.0f) return true;
    }
    if constexpr (C >= 2u) {
        if ((f32_to_bits(acc.v1) & 0x7FFFFFFFu) == 0u) {
            for (uint32_t i = 0u; i < count; ++i)
                if (m1[(uint32_t(g_list[i]) << 5) + j] != 0.0f) return true;
        }
    }
    if constexpr (C >= 3u) {
        if ((f32_to_bits(acc.v2) & 0x7FFFFFFFu) == 0u) {
            for (uint32_t i = 0u; i < count; ++i)
                if (m2[(uint32_t(g_list[i]) << 5) + j] != 0.0f) return true;
        }
    }
    if constexpr (C >= 4u) {
        if ((f32_to_bits(acc.v3) & 0x7FFFFFFFu) == 0u) {
            for (uint32_t i = 0u; i < count; ++i)
                if (m3[(uint32_t(g_list[i]) << 5) + j] != 0.0f) return true;
        }
    }
    return false;
}

template <uint32_t C>
W2_HD Acc4 w2_eval_leaf(uint32_t j, uint32_t n, uint32_t N, uint32_t G,
                             uint32_t count, const uint8_t* g_list,
                             const uint8_t* nm_nibbles, const uint8_t* nm_scales,
                             const float* m0, const float* m1, const float* m2,
                             const float* m3, uint32_t& local_err,
                             uint32_t* retry_counter) {
    Acc4 acc = w2_leaf_active<C>(j, n, N, count, g_list, nm_nibbles, nm_scales, m0, m1,
                                 m2, m3, local_err);
    if (w2_leaf_needs_dense_replay<C>(acc, j, count, g_list, m0, m1, m2, m3)) {
        if (retry_counter != nullptr) ++(*retry_counter);
        acc = w2_leaf_dense<C>(j, n, N, G, nm_nibbles, nm_scales, m0, m1, m2, m3,
                               local_err);
    }
    return acc;
}

// ---------------------------------------------------------------------------
// Host reference emulation (test/bench only; excluded from device compilation).
// Weight buffers hold num_experts contiguous experts:
//   dense_scales[eid*N*G + n*G + g], dense_nibbles[eid*N*G*16 + (n*G+g)*16]
//   nm_nibbles[eid*K*(N/2) + k*(N/2) + n/2], nm_scales[eid*G*N + g*N + n]
//   force_masks[eid*G + g]
// ---------------------------------------------------------------------------
inline uint32_t run_w2_dense_host(const float* mid, const uint8_t* dense_scales,
                                  const uint8_t* dense_nibbles,
                                  const CompactRouteTable& table, uint32_t U, uint32_t M,
                                  uint32_t N, uint32_t K, uint32_t top_k,
                                  uint32_t num_experts, float* slot_out) {
    const uint32_t dim_err = w2_dim_error(M, N, K, top_k, num_experts);
    if (dim_err != kErrNone) return dim_err;
    if (U > kMaxCompactEntries) return kErrLaunchContract;
    HostWeightTable wt;
    fill_host_weight_table(wt);
    const uint32_t G = K / kMxfp4Block;
    uint32_t err = kErrNone;
    for (uint32_t z = 0u; z < U; ++z) {
        const CompactRouteEntry e = table.entries[z];
        const uint32_t ent_err = route_entry_error(e, M, top_k, num_experts);
        if (ent_err != kErrNone) {
            err |= ent_err;
            continue;
        }
        if (e.expert_id == kNoExpert) continue;
        const uint32_t eid = uint32_t(e.expert_id);
        const uint32_t mask = uint32_t(e.token_mask);
        uint32_t out_idx[4] = {0u, 0u, 0u, 0u};
        uint32_t c = 0u;
        for (uint32_t m = 0u; m < M; ++m) {
            if ((mask & (1u << m)) != 0u) {
                out_idx[c] = m * top_k + uint32_t(e.slot_indices[m]);
                ++c;
            }
        }
        const uint8_t* scales_e = dense_scales + size_t(eid) * N * G;
        const uint8_t* nibbles_e = dense_nibbles + size_t(eid) * N * G * 16u;
        for (uint32_t n = 0u; n < N; ++n) {
            alignas(64) float lanes[4][32] = {};
            for (uint32_t g = 0u; g < G; ++g) {
                const uint8_t sc = scales_e[size_t(n) * G + g];
                if (sc == 0xFFu) err |= kErrScaleNaN;
                const uint8_t* blk = nibbles_e + (size_t(n) * G + g) * 16u;
                for (uint32_t j = 0u; j < kMxfp4Block; ++j) {
                    const uint8_t nib = dense_block_nibble(blk, j);
                    const float w = wt.v[sc][nib];
                    if (sc != 0xFFu && !is_finite_f32(w))
                        err |= kErrNonFiniteCompute;
                    const uint32_t kcol = g * kMxfp4Block + j;
                    for (uint32_t lm = 0u; lm < c; ++lm) {
                        const float x = mid[size_t(out_idx[lm]) * K + kcol];
                        if (!is_finite_f32(x)) err |= kErrNonFiniteInput;
                        lanes[lm][j] = strict_f32_fma(w, x, lanes[lm][j]);
                    }
                }
            }
            for (uint32_t lm = 0u; lm < c; ++lm) {
                const float total = tree_reduce32_host(lanes[lm]);
                if (!is_finite_f32(total)) err |= kErrNonFiniteCompute;
                slot_out[size_t(out_idx[lm]) * N + n] = total;
            }
        }
    }
    return err;
}

template <uint32_t C>
inline uint32_t run_w2_gated_entry_host(const uint8_t* nm_nibbles,
                                        const uint8_t* nm_scales, uint32_t N, uint32_t G,
                                        const uint16_t* counts, const uint8_t* glists,
                                        const float* m0, const float* m1,
                                        const float* m2, const float* m3,
                                        const uint32_t out_idx[4], float* slot_out,
                                        uint32_t& retries) {
    uint32_t err = kErrNone;
    for (uint32_t n = 0u; n < N; ++n) {
        float cval0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float cval1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float cval2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float cval3[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t jj = 0u; jj < 4u; ++jj) {
            auto leaf = [&](uint32_t j) -> Acc4 {
                const uint32_t cnt = uint32_t(counts[j]);
                const uint8_t* list = glists + size_t(j) * G;
                return w2_eval_leaf<C>(j, n, N, G, cnt, list, nm_nibbles, nm_scales, m0,
                                       m1, m2, m3, err, &retries);
            };
            const Acc4 s0 = leaf(jj);
            const Acc4 s16 = leaf(jj + 16u);
            const Acc4 A0 = acc_add<C>(s0, s16);
            const Acc4 s8 = leaf(jj + 8u);
            const Acc4 s24 = leaf(jj + 24u);
            const Acc4 A8 = acc_add<C>(s8, s24);
            const Acc4 B0 = acc_add<C>(A0, A8);
            const Acc4 s4 = leaf(jj + 4u);
            const Acc4 s20 = leaf(jj + 20u);
            const Acc4 A4 = acc_add<C>(s4, s20);
            const Acc4 s12 = leaf(jj + 12u);
            const Acc4 s28 = leaf(jj + 28u);
            const Acc4 A12 = acc_add<C>(s12, s28);
            const Acc4 B4 = acc_add<C>(A4, A12);
            const Acc4 Cj = acc_add<C>(B0, B4);
            cval0[jj] = Cj.v0;
            if constexpr (C >= 2u) cval1[jj] = Cj.v1;
            if constexpr (C >= 3u) cval2[jj] = Cj.v2;
            if constexpr (C >= 4u) cval3[jj] = Cj.v3;
        }
        {
            const float d0 = strict_f32_add(cval0[0], cval0[2]);
            const float d1 = strict_f32_add(cval0[1], cval0[3]);
            const float e0 = strict_f32_add(d0, d1);
            if (!is_finite_f32(e0)) err |= kErrNonFiniteCompute;
            slot_out[size_t(out_idx[0]) * N + n] = e0;
        }
        if constexpr (C >= 2u) {
            const float d0 = strict_f32_add(cval1[0], cval1[2]);
            const float d1 = strict_f32_add(cval1[1], cval1[3]);
            const float e1 = strict_f32_add(d0, d1);
            if (!is_finite_f32(e1)) err |= kErrNonFiniteCompute;
            slot_out[size_t(out_idx[1]) * N + n] = e1;
        }
        if constexpr (C >= 3u) {
            const float d0 = strict_f32_add(cval2[0], cval2[2]);
            const float d1 = strict_f32_add(cval2[1], cval2[3]);
            const float e2 = strict_f32_add(d0, d1);
            if (!is_finite_f32(e2)) err |= kErrNonFiniteCompute;
            slot_out[size_t(out_idx[2]) * N + n] = e2;
        }
        if constexpr (C >= 4u) {
            const float d0 = strict_f32_add(cval3[0], cval3[2]);
            const float d1 = strict_f32_add(cval3[1], cval3[3]);
            const float e3 = strict_f32_add(d0, d1);
            if (!is_finite_f32(e3)) err |= kErrNonFiniteCompute;
            slot_out[size_t(out_idx[3]) * N + n] = e3;
        }
    }
    return err;
}

// Run the gated reference with prebuilt per-entry lists (counts[U*32],
// g_lists[U*32*G]). Exposed so tests can verify negative controls that mutate
// the compact active lists.
inline uint32_t run_w2_gated_with_lists_host(
    const float* mid, const uint8_t* nm_nibbles, const uint8_t* nm_scales,
    const CompactRouteTable& table, uint32_t U, uint32_t M, uint32_t N, uint32_t K,
    uint32_t top_k, uint32_t num_experts, const uint16_t* counts_all,
    const uint8_t* glists_all, float* slot_out, uint32_t* retry_count = nullptr) {
    const uint32_t dim_err = w2_dim_error(M, N, K, top_k, num_experts);
    if (dim_err != kErrNone) return dim_err;
    if (U > kMaxCompactEntries) return kErrLaunchContract;
    const uint32_t G = K / kMxfp4Block;
    uint32_t err = kErrNone;
    uint32_t retries = 0u;
    for (uint32_t z = 0u; z < U; ++z) {
        const CompactRouteEntry e = table.entries[z];
        const uint32_t ent_err = route_entry_error(e, M, top_k, num_experts);
        if (ent_err != kErrNone) {
            err |= ent_err;
            continue;
        }
        if (e.expert_id == kNoExpert) continue;
        const uint32_t eid = uint32_t(e.expert_id);
        const uint32_t mask = uint32_t(e.token_mask);
        uint32_t out_idx[4] = {0u, 0u, 0u, 0u};
        uint32_t c = 0u;
        for (uint32_t m = 0u; m < M; ++m) {
            if ((mask & (1u << m)) != 0u) {
                out_idx[c] = m * top_k + uint32_t(e.slot_indices[m]);
                ++c;
            }
        }
        const uint8_t* nibbles_e = nm_nibbles + size_t(eid) * nm_nibble_bytes(N, K);
        const uint8_t* scales_e = nm_scales + size_t(eid) * nm_scale_bytes(N, K);
        const uint16_t* counts = counts_all + size_t(z) * 32u;
        const uint8_t* glists = glists_all + size_t(z) * 32u * G;
        const float* m0 = mid + size_t(out_idx[0]) * K;
        const float* m1 = (c > 1u) ? (mid + size_t(out_idx[1]) * K) : m0;
        const float* m2 = (c > 2u) ? (mid + size_t(out_idx[2]) * K) : m0;
        const float* m3 = (c > 3u) ? (mid + size_t(out_idx[3]) * K) : m0;
        switch (c) {
            case 1u:
                err |= run_w2_gated_entry_host<1u>(nibbles_e, scales_e, N, G, counts,
                                                   glists, m0, m1, m2, m3, out_idx,
                                                   slot_out, retries);
                break;
            case 2u:
                err |= run_w2_gated_entry_host<2u>(nibbles_e, scales_e, N, G, counts,
                                                   glists, m0, m1, m2, m3, out_idx,
                                                   slot_out, retries);
                break;
            case 3u:
                err |= run_w2_gated_entry_host<3u>(nibbles_e, scales_e, N, G, counts,
                                                   glists, m0, m1, m2, m3, out_idx,
                                                   slot_out, retries);
                break;
            case 4u:
                err |= run_w2_gated_entry_host<4u>(nibbles_e, scales_e, N, G, counts,
                                                   glists, m0, m1, m2, m3, out_idx,
                                                   slot_out, retries);
                break;
            default:
                err |= kErrRouteTable;
                break;
        }
    }
    if (retry_count != nullptr) *retry_count = retries;
    return err;
}

inline uint32_t run_w2_gated_host(const float* mid, const uint8_t* nm_nibbles,
                                  const uint8_t* nm_scales, const uint32_t* force_masks,
                                  const CompactRouteTable& table, uint32_t U, uint32_t M,
                                  uint32_t N, uint32_t K, uint32_t top_k,
                                  uint32_t num_experts, float* slot_out,
                                  uint32_t* retry_count = nullptr) {
    const uint32_t dim_err = w2_dim_error(M, N, K, top_k, num_experts);
    if (dim_err != kErrNone) return dim_err;
    if (U > kMaxCompactEntries) return kErrLaunchContract;
    const uint32_t G = K / kMxfp4Block;
    std::vector<uint16_t> counts_all(size_t(U) * 32u, 0u);
    std::vector<uint8_t> glists_all(size_t(U) * 32u * G, 0u);
    alignas(64) uint32_t masks[kMaxBlocks];
    uint32_t build_err = kErrNone;
    for (uint32_t z = 0u; z < U; ++z) {
        const CompactRouteEntry e = table.entries[z];
        const uint32_t ent_err = route_entry_error(e, M, top_k, num_experts);
        if (ent_err != kErrNone) {
            build_err |= ent_err;
            continue;
        }
        if (e.expert_id == kNoExpert) continue;
        const uint32_t eid = uint32_t(e.expert_id);
        build_err |= build_entry_masks_lists_host(
            mid, e, M, K, top_k, num_experts, force_masks + size_t(eid) * G, masks,
            counts_all.data() + size_t(z) * 32u,
            glists_all.data() + size_t(z) * 32u * G);
    }
    uint32_t retries = 0u;
    const uint32_t run_err = run_w2_gated_with_lists_host(
        mid, nm_nibbles, nm_scales, table, U, M, N, K, top_k, num_experts,
        counts_all.data(), glists_all.data(), slot_out, &retries);
    if (retry_count != nullptr) *retry_count = retries;
    return build_err | run_err;
}

#endif  // !__HIP_DEVICE_COMPILE__

}  // namespace relu2w2
