#pragma once
// Zero-scan compact-metadata MXFP4 routed-expert kernel specification.
//
// Target: gfx1151 (RDNA 3.5, wave32), M<=4 tokens/top_k<=10, F32 activations/mid/slot/out,
// packed MXFP4 weights (U8 E2M1 + per-32 E8M0, GGML split-half nibble order).
//
// Lossless arithmetic contract (bit-exact with research128/obl/full-a/observed.hpp and
// lab/group-310 / ld320 reference):
//   * lane j owns k = j + 32*g, strict FMA over g ascending;
//   * residue reduction tree order 16, 8, 4, 2, 1 with strict adds;
//   * relu2: z = clamp_scale * tanh(x * (1/clamp_scale)), out = (z > 0) ? z*z : 0;
//   * combine: slot order 0..top_k-1, strict mul then add, -1 padding skipped.
// No FP64 anywhere. Device compilation never includes the host emulation block.
//
// Compact routing table (produced once per MoE layer by zeroscan_compact_kernel or the
// deterministic host path):
//   logical entry { uint16_t expert_id, uint8_t token_mask, uint8_t slot_indices[4] } = 7 B;
//   stored 8-B aligned (1 B explicit zero reserved) so each entry is one aligned 64-bit load.
//   40 entries = 320 B total (280 B logical payload), occupying ten 32-B sectors.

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

#if defined(__HIPCC__)
#define ZSCAN_HD __host__ __device__ __forceinline__
#else
#define ZSCAN_HD inline
#endif

namespace zeroscan {

inline constexpr uint32_t kMxfp4Block = 32u;
inline constexpr uint32_t kSwizzleTileN = 16u;
inline constexpr uint32_t kTopK = 10u;
inline constexpr uint32_t kMaxWindowTokens = 4u;
inline constexpr uint32_t kMaxSelections = 40u;
inline constexpr uint32_t kMaxCompactEntries = 40u;
inline constexpr uint32_t kMaxExpertId = 0xFFFEu;  // 0xFFFF reserved as sentinel
inline constexpr uint16_t kNoExpert = 0xFFFFu;
inline constexpr uint32_t kMaxGridDimYZ = 65535u;
inline constexpr float kClampScale = 16.0f;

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
static_assert(alignof(SwizzlePanel16) == 16u, "SwizzlePanel16 must stay 16-byte aligned");
static_assert(offsetof(SwizzlePanel16, scales) == 0u, "scales offset");
static_assert(offsetof(SwizzlePanel16, data) == 16u, "data offset");

struct alignas(8) CompactRouteEntry {
    uint16_t expert_id;        // valid 0..num_experts-1; kNoExpert = inactive sentinel
    uint8_t token_mask;        // bits 0..M-1 (4-bit window)
    uint8_t slot_indices[4];   // top_k slot index for each active token
    uint8_t reserved;          // must be 0; explicit pad keeps 8-B aligned entry
};
static_assert(sizeof(CompactRouteEntry) == 8u, "7 B payload + 1 B pad, 8-B aligned");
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

ZSCAN_HD constexpr uint32_t ceil_div_u32(uint32_t n, uint32_t d) {
    if (n == 0u || d == 0u) return 0u;
    return 1u + (n - 1u) / d;
}

ZSCAN_HD constexpr uint32_t ordered_elem_grid_x(uint32_t n,
                                                uint32_t threads_per_block = 128u) {
    return ceil_div_u32(n, threads_per_block);
}

ZSCAN_HD bool is_ptr_aligned(const void* p, size_t align) {
    return p != nullptr && align != 0u &&
           ((reinterpret_cast<uintptr_t>(p) & (align - 1u)) == 0u);
}

ZSCAN_HD uint32_t f32_to_bits(float x) { return __builtin_bit_cast(uint32_t, x); }
ZSCAN_HD float bits_to_f32(uint32_t u) { return __builtin_bit_cast(float, u); }
ZSCAN_HD bool is_finite_f32(float f) {
    return (f32_to_bits(f) & 0x7F800000u) != 0x7F800000u;
}

// Strict noncontracted FP32 ops (same device inline asm and host volatile convention as
// lab/group-310/flash_ld310_primitives.hpp:81-115).
ZSCAN_HD float strict_f32_mul(float a, float b) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    float out;
    asm("v_mul_f32 %0, %1, %2" : "=v"(out) : "v"(a), "v"(b));
    return out;
#else
    volatile float p = a * b;
    return p;
#endif
}

ZSCAN_HD float strict_f32_add(float a, float b) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    float out;
    asm("v_add_f32 %0, %1, %2" : "=v"(out) : "v"(a), "v"(b));
    return out;
#else
    volatile float s = a + b;
    return s;
#endif
}

ZSCAN_HD float strict_f32_fma(float a, float b, float c) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    float out;
    asm("v_fma_f32 %0, %1, %2, %3" : "=v"(out) : "v"(a), "v"(b), "v"(c));
    return out;
#else
    return fmaf(a, b, c);
#endif
}

ZSCAN_HD float strict_mul_then_add(float acc, float w, float x) {
    return strict_f32_add(acc, strict_f32_mul(w, x));
}

// OCP E2M1 decode preserving signed zero (flash_mxfp4_spec.hpp:221-225).
ZSCAN_HD float decode_e2m1_f32(uint8_t nibble) {
    const uint32_t m = nibble & 7u;
    const uint32_t mag = (m < 2u) ? (m * 0x3F000000u) : ((252u + m) << 22);
    const uint32_t sign = uint32_t(nibble & 8u) << 28;
    return bits_to_f32(mag | sign);
}

// FTZ-immune E8M0 scale apply (flash_mxfp4_spec.hpp:247-251).
ZSCAN_HD float scale_f32_ftz_safe(float val, uint8_t e8m0) {
    if (e8m0 == 0xFFu) return bits_to_f32(0x7FC00000u);
    if (e8m0 == 0x00u) return (val * 0x1p-64f) * 0x1p-63f;
    return val * bits_to_f32(uint32_t(e8m0) << 23);
}

// GGML table canonicalizes both zero nibbles to +0 (flash_lanetree_f32.hpp:45-48).
ZSCAN_HD float weight_from_panel(uint8_t nib, uint8_t s_code) {
    const float e = (nib == 8u || nib == 0u) ? 0.0f : decode_e2m1_f32(nib);
    return scale_f32_ftz_safe(e, s_code);
}

// 32-lane residue extraction: lane j owns k=j+32g; word = swiz4[j>>3]; e=j&7 selects
// byte (e&3) and high/low nibble (e>>2) (flash_lanetree_f32.hpp:33-38).
ZSCAN_HD uint8_t lane_nibble_word(uint32_t word, uint32_t j) {
    const uint32_t e = j & 7u;
    const uint32_t byte = (word >> (8u * (e & 3u))) & 0xFFu;
    return uint8_t((byte >> ((e >> 2) * 4u)) & 0x0Fu);
}

// Single aligned 4-B loaded word for lane's 8-lane group (16-B row is 16-B aligned by ABI,
// so row + 4*(lane>>3) is always 4-B aligned). One global_load_b32 per block for all 32
// lanes instead of the divergent b96+b32 select sequence in group-310.
ZSCAN_HD uint32_t load_panel_word_for_lane(const uint8_t row[16], uint32_t lane) {
    const uint8_t* src = row + ((lane >> 3) << 2);
    const void* aligned_src = __builtin_assume_aligned(src, 4);
    uint32_t word = 0u;
    __builtin_memcpy(&word, aligned_src, sizeof(word));
    return word;
}

#if defined(__HIPCC__)
template <uint32_t Mask>
ZSCAN_HD float wave32_xor_f32(float v) {
    static_assert(Mask == 1u || Mask == 2u || Mask == 4u || Mask == 8u || Mask == 16u);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    uint32_t u = f32_to_bits(v);
    if constexpr (Mask == 16u) {
        u = __builtin_amdgcn_permlanex16(0, u, 0x76543210u, 0xFEDCBA98u, false, true);
    } else if constexpr (Mask >= 4u) {
        u = __builtin_amdgcn_ds_swizzle(u, 31u | (Mask << 10));
    } else if constexpr (Mask == 2u) {
        u = __builtin_amdgcn_update_dpp(0, u, 0x4Eu, 15, 15, true);
    } else {
        u = __builtin_amdgcn_update_dpp(0, u, 0xB1u, 15, 15, true);
    }
    return bits_to_f32(u);
#else
    return __shfl_xor(v, int(Mask), 32);
#endif
}

// Exact 32-lane residue reduction order: 16, 8, 4, 2, 1.
ZSCAN_HD float tree_reduce32_wave(float v) {
    v = strict_f32_add(v, wave32_xor_f32<16u>(v));
    v = strict_f32_add(v, wave32_xor_f32<8u>(v));
    v = strict_f32_add(v, wave32_xor_f32<4u>(v));
    v = strict_f32_add(v, wave32_xor_f32<2u>(v));
    v = strict_f32_add(v, wave32_xor_f32<1u>(v));
    return v;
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

ZSCAN_HD float tanh_f32(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
    return tanhf(x);
#else
    return std::tanh(x);
#endif
}

// F32 tanh-relu^2 with clamp_scale (lanetree_hip.hpp:37-59 / observed.hpp:318-326).
ZSCAN_HD float relu2_impl(float x, float clamp_scale, uint32_t& err) {
    if (!is_finite_f32(clamp_scale) || !(clamp_scale > 0.0f)) {
        err |= kErrInvalidDim;
        return bits_to_f32(0x7FC00000u);
    }
    if (!is_finite_f32(x)) {
        err |= kErrNonFiniteCompute;
        return bits_to_f32(0x7FC00000u);
    }
    const float arg = strict_f32_mul(x, 1.0f / clamp_scale);
    const float z = strict_f32_mul(clamp_scale, tanh_f32(arg));
    if (!is_finite_f32(z)) {
        err |= kErrNonFiniteCompute;
        return bits_to_f32(0x7FC00000u);
    }
    const float rel = (z > 0.0f) ? z : 0.0f;
    const float out = strict_f32_mul(rel, rel);
    if (!is_finite_f32(out)) err |= kErrNonFiniteCompute;
    return out;
}

// ---------------------------------------------------------------------------
// Launch/dimension validation helpers (shared by device kernels and host tests).
// ---------------------------------------------------------------------------
ZSCAN_HD uint32_t w12_dim_error(uint32_t M, uint32_t N, uint32_t K, uint32_t top_k,
                                uint32_t num_experts, float clamp_scale,
                                bool require_clamp) {
    uint32_t err = kErrNone;
    if (M == 0u || M > kMaxWindowTokens || N == 0u || (N % kSwizzleTileN) != 0u ||
        K == 0u || (K % kMxfp4Block) != 0u || top_k == 0u || top_k > kTopK ||
        num_experts == 0u || num_experts > kMaxExpertId || M * top_k > kMaxSelections)
        err |= kErrInvalidDim;
    if (require_clamp && (!is_finite_f32(clamp_scale) || !(clamp_scale > 0.0f)))
        err |= kErrInvalidDim;
    return err;
}

ZSCAN_HD uint32_t compact_dim_error(uint32_t M, uint32_t top_k, uint32_t num_experts) {
    if (M == 0u || M > kMaxWindowTokens || top_k == 0u || top_k > kTopK ||
        num_experts == 0u || num_experts > kMaxExpertId ||
        M * top_k > kMaxSelections)
        return kErrInvalidDim;
    return kErrNone;
}

ZSCAN_HD uint32_t combine_dim_error(uint32_t M, uint32_t N, uint32_t top_k,
                                    uint32_t num_experts) {
    if (M == 0u || N == 0u || top_k == 0u || num_experts == 0u) return kErrInvalidDim;
    return kErrNone;
}

ZSCAN_HD bool w12_bad_launch(const void* act, const void* panels, const void* route,
                             const void* out, const void* err_flag, uint32_t block_x,
                             uint32_t block_y, uint32_t block_z, uint32_t grid_x,
                             uint32_t grid_y, uint32_t grid_z, uint32_t N) {
    return block_x != 128u || block_y != 1u || block_z != 1u ||
           grid_x < ceil_div_u32(N, 4u) || grid_x > kMaxGridDimYZ ||
           grid_y != 1u || grid_y > kMaxGridDimYZ ||
           grid_z == 0u || grid_z > kMaxCompactEntries ||
           !is_ptr_aligned(act, 4u) || !is_ptr_aligned(panels, 16u) ||
           !is_ptr_aligned(route, 8u) || !is_ptr_aligned(out, 4u) ||
           (err_flag != nullptr && !is_ptr_aligned(err_flag, 4u));
}

ZSCAN_HD bool compact_bad_launch(const void* ids, const void* table, const void* route_count,
                                 const void* err_flag, uint32_t block_x, uint32_t block_y,
                                 uint32_t block_z, uint32_t grid_x, uint32_t grid_y,
                                 uint32_t grid_z) {
    return block_x != 32u || block_y != 1u || block_z != 1u ||
           grid_x != 1u || grid_y != 1u || grid_z != 1u ||
           !is_ptr_aligned(ids, 4u) || !is_ptr_aligned(table, 8u) ||
           (route_count != nullptr && !is_ptr_aligned(route_count, 4u)) ||
           (err_flag != nullptr && !is_ptr_aligned(err_flag, 4u));
}

ZSCAN_HD bool combine_bad_launch(const void* slot, const void* ids, const void* wts,
                                 const void* out, const void* err_flag, uint32_t block_x,
                                 uint32_t block_y, uint32_t block_z, uint32_t grid_x,
                                 uint32_t grid_y, uint32_t grid_z, uint32_t M,
                                 uint32_t N) {
    const uint32_t need_gx = ordered_elem_grid_x(N, 128u);
    return block_x != 128u || block_y != 1u || block_z != 1u ||
           grid_x == 0u || grid_x < need_gx ||
           grid_x > kMaxGridDimYZ || grid_y < M || grid_y > kMaxGridDimYZ ||
           grid_z != 1u ||
           !is_ptr_aligned(slot, 4u) || !is_ptr_aligned(ids, 4u) ||
           !is_ptr_aligned(wts, 4u) || !is_ptr_aligned(out, 4u) ||
           (err_flag != nullptr && !is_ptr_aligned(err_flag, 4u));
}

// ---------------------------------------------------------------------------
// Compact routing table construction (bounded O(M*top_k * U) <= 1600 iterations).
// Deterministic first-occurrence order; one entry per unique non-padding expert;
// token_mask bit m set with slot_indices[m] = top_k slot of token m.
// Returns sticky error bits. Each (token, expert) may appear at most once because the
// 4-bit token_mask + slot_indices[4] representation encodes one slot per token; a
// same-token duplicate sets kErrRouteDuplicate and keeps the first occurrence.
// ---------------------------------------------------------------------------
ZSCAN_HD uint32_t compact_route_table_impl(const int32_t* ids, uint32_t M, uint32_t top_k,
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

ZSCAN_HD uint32_t route_entry_error(const CompactRouteEntry& e, uint32_t M, uint32_t top_k,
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
        if ((mask & (1u << m)) != 0u && e.slot_indices[m] >= top_k) return kErrRouteTable;
    }
    return kErrNone;
}

// ---------------------------------------------------------------------------
// Host-only reference emulation of the exact table-driven schedule (test/probe only;
// excluded from device compilation).
// ---------------------------------------------------------------------------
#if !defined(__HIP_DEVICE_COMPILE__)

inline uint32_t run_w1_host(const float* x_lat, const SwizzlePanel16* w1,
                            const CompactRouteTable& table, uint32_t U, uint32_t M,
                            uint32_t N, uint32_t K, uint32_t top_k, uint32_t num_experts,
                            float clamp_scale, float* mid) {
    const uint32_t dim_err = w12_dim_error(M, N, K, top_k, num_experts, clamp_scale, true);
    if (dim_err != kErrNone) return dim_err;
    if (U > kMaxCompactEntries) return kErrLaunchContract;

    uint32_t err = kErrNone;
    const uint32_t blocks = K / kMxfp4Block;
    const uint32_t tiles = N / kSwizzleTileN;
    const uint64_t pp = uint64_t(tiles) * uint64_t(blocks);
    for (uint32_t z = 0u; z < U; ++z) {
        const CompactRouteEntry e = table.entries[z];
        const uint32_t ent_err = route_entry_error(e, M, top_k, num_experts);
        if (ent_err != kErrNone) {
            err |= ent_err;
            continue;
        }
        if (e.expert_id == kNoExpert) continue;
        const uint32_t mask = uint32_t(e.token_mask);
        uint32_t tok[4] = {0u, 0u, 0u, 0u};
        uint32_t slot[4] = {0u, 0u, 0u, 0u};
        uint32_t c = 0u;
        for (uint32_t m = 0u; m < M; ++m) {
            if ((mask & (1u << m)) != 0u) {
                tok[c] = m;
                slot[c] = uint32_t(e.slot_indices[m]);
                ++c;
            }
        }
        const SwizzlePanel16* ep = w1 + size_t(e.expert_id) * pp;
        for (uint32_t t = 0u; t < tiles; ++t) {
            const SwizzlePanel16* tp = ep + size_t(t) * blocks;
            for (uint32_t r = 0u; r < kSwizzleTileN; ++r) {
                alignas(64) float lanes[4][32]{};
                uint32_t local_err = kErrNone;
                for (uint32_t g = 0u; g < blocks; ++g) {
                    const SwizzlePanel16& panel = tp[g];
                    const uint8_t sc = panel.scales[r];
                    if (sc == 0xFFu) local_err |= kErrScaleNaN;
                    uint32_t words[4];
                    std::memcpy(words, panel.data[r], sizeof(words));
                    for (uint32_t j = 0u; j < 32u; ++j) {
                        const uint8_t nib = lane_nibble_word(words[j >> 3], j);
                        const float w = weight_from_panel(nib, sc);
                        if (sc != 0xFFu && !is_finite_f32(w))
                            local_err |= kErrNonFiniteCompute;
                        for (uint32_t lm = 0u; lm < c; ++lm) {
                            const float x =
                                x_lat[size_t(tok[lm]) * K + size_t(g) * kMxfp4Block + j];
                            if (!is_finite_f32(x)) local_err |= kErrNonFiniteInput;
                            lanes[lm][j] = strict_f32_fma(w, x, lanes[lm][j]);
                        }
                    }
                }
                const uint32_t row = t * kSwizzleTileN + r;
                for (uint32_t lm = 0u; lm < c; ++lm) {
                    const float total = tree_reduce32_host(lanes[lm]);
                    if (!is_finite_f32(total)) local_err |= kErrNonFiniteCompute;
                    const uint32_t out_idx = tok[lm] * top_k + slot[lm];
                    mid[size_t(out_idx) * N + row] =
                        relu2_impl(total, clamp_scale, local_err);
                }
                err |= local_err;
            }
        }
    }
    return err;
}

inline uint32_t run_w2_host(const float* mid, const SwizzlePanel16* w2,
                            const CompactRouteTable& table, uint32_t U, uint32_t M,
                            uint32_t N, uint32_t K, uint32_t top_k, uint32_t num_experts,
                            float* slot_out) {
    const uint32_t dim_err = w12_dim_error(M, N, K, top_k, num_experts, 1.0f, false);
    if (dim_err != kErrNone) return dim_err;
    if (U > kMaxCompactEntries) return kErrLaunchContract;

    uint32_t err = kErrNone;
    const uint32_t blocks = K / kMxfp4Block;
    const uint32_t tiles = N / kSwizzleTileN;
    const uint64_t pp = uint64_t(tiles) * uint64_t(blocks);
    for (uint32_t z = 0u; z < U; ++z) {
        const CompactRouteEntry e = table.entries[z];
        const uint32_t ent_err = route_entry_error(e, M, top_k, num_experts);
        if (ent_err != kErrNone) {
            err |= ent_err;
            continue;
        }
        if (e.expert_id == kNoExpert) continue;
        const uint32_t mask = uint32_t(e.token_mask);
        uint32_t out_idx[4] = {0u, 0u, 0u, 0u};
        uint32_t c = 0u;
        for (uint32_t m = 0u; m < M; ++m) {
            if ((mask & (1u << m)) != 0u) {
                out_idx[c] = m * top_k + uint32_t(e.slot_indices[m]);
                ++c;
            }
        }
        const SwizzlePanel16* ep = w2 + size_t(e.expert_id) * pp;
        for (uint32_t t = 0u; t < tiles; ++t) {
            const SwizzlePanel16* tp = ep + size_t(t) * blocks;
            for (uint32_t r = 0u; r < kSwizzleTileN; ++r) {
                alignas(64) float lanes[4][32]{};
                uint32_t local_err = kErrNone;
                for (uint32_t g = 0u; g < blocks; ++g) {
                    const SwizzlePanel16& panel = tp[g];
                    const uint8_t sc = panel.scales[r];
                    if (sc == 0xFFu) local_err |= kErrScaleNaN;
                    uint32_t words[4];
                    std::memcpy(words, panel.data[r], sizeof(words));
                    for (uint32_t j = 0u; j < 32u; ++j) {
                        const uint8_t nib = lane_nibble_word(words[j >> 3], j);
                        const float w = weight_from_panel(nib, sc);
                        if (sc != 0xFFu && !is_finite_f32(w))
                            local_err |= kErrNonFiniteCompute;
                        for (uint32_t lm = 0u; lm < c; ++lm) {
                            const float x =
                                mid[size_t(out_idx[lm]) * K + size_t(g) * kMxfp4Block + j];
                            if (!is_finite_f32(x)) local_err |= kErrNonFiniteInput;
                            lanes[lm][j] = strict_f32_fma(w, x, lanes[lm][j]);
                        }
                    }
                }
                const uint32_t row = t * kSwizzleTileN + r;
                for (uint32_t lm = 0u; lm < c; ++lm) {
                    const float total = tree_reduce32_host(lanes[lm]);
                    if (!is_finite_f32(total)) local_err |= kErrNonFiniteCompute;
                    slot_out[size_t(out_idx[lm]) * N + row] = total;
                }
                err |= local_err;
            }
        }
    }
    return err;
}

inline uint32_t run_combine_host(const float* slot_partial, const int32_t* ids,
                                 const float* weights, uint32_t M, uint32_t N,
                                 uint32_t top_k, uint32_t num_experts, float* out) {
    const uint32_t dim_err = combine_dim_error(M, N, top_k, num_experts);
    if (dim_err != kErrNone) return dim_err;
    uint32_t err = kErrNone;
    for (uint32_t m = 0u; m < M; ++m) {
        for (uint32_t col = 0u; col < N; ++col) {
            float acc = 0.0f;
            for (uint32_t sl = 0u; sl < top_k; ++sl) {
                const int32_t eid = ids[size_t(m) * top_k + sl];
                if (eid == -1) continue;
                if (eid < -1 || uint32_t(eid) >= num_experts) {
                    err |= kErrExpertOob;
                    continue;
                }
                const float rw = weights[size_t(m) * top_k + sl];
                const float sv =
                    slot_partial[(size_t(m) * top_k + sl) * N + col];
                if (!is_finite_f32(rw)) err |= kErrNonFiniteInput;
                if (!is_finite_f32(sv)) err |= kErrNonFiniteCompute;
                acc = strict_mul_then_add(acc, rw, sv);
            }
            if (!is_finite_f32(acc)) err |= kErrNonFiniteCompute;
            out[size_t(m) * N + col] = acc;
        }
    }
    return err;
}

struct HostLayerOutput {
    std::vector<float> mid;
    std::vector<float> slot;
    std::vector<float> out;
    CompactRouteTable table{};
    uint32_t U = 0u;
    uint32_t err = kErrNone;
};

inline HostLayerOutput run_layer_host(const float* x_lat, const SwizzlePanel16* w1,
                                      const SwizzlePanel16* w2, uint32_t M, uint32_t N_w1,
                                      uint32_t K_w1, uint32_t N_w2, uint32_t top_k,
                                      uint32_t num_experts, const int32_t* ids,
                                      const float* weights, float clamp_scale) {
    HostLayerOutput res;
    res.mid.assign(size_t(M) * top_k * N_w1, 0.0f);
    res.slot.assign(size_t(M) * top_k * N_w2, 0.0f);
    res.out.assign(size_t(M) * N_w2, 0.0f);
    res.err = compact_route_table_impl(ids, M, top_k, num_experts, &res.table, &res.U);
    if (res.U > 0u) {
        res.err |= run_w1_host(x_lat, w1, res.table, res.U, M, N_w1, K_w1, top_k,
                               num_experts, clamp_scale, res.mid.data());
        res.err |= run_w2_host(res.mid.data(), w2, res.table, res.U, M, N_w2, N_w1,
                               top_k, num_experts, res.slot.data());
    }
    res.err |= run_combine_host(res.slot.data(), ids, weights, M, N_w2, top_k,
                                num_experts, res.out.data());
    return res;
}

#endif  // !__HIP_DEVICE_COMPILE__

}  // namespace zeroscan
