// Standalone gfx1151 wave32 kernels for Mistral 5 Flash top-2048 selection:
// A37 eight-token block maxima, exact 2049-block shortlist, and a production
// matched full-scan radix baseline. No FP64, no VGPR/SGPR scratch allocation.
#pragma once
#include <cstddef>
#include <cstdint>
#include <hip/hip_runtime.h>
#include "index_2049_spec.hpp"

#if defined(__HIPCC__) && defined(__AMDGCN__)
#if defined(__AMDGCN_WAVE_SIZE__) && (__AMDGCN_WAVE_SIZE__ != 32)
#error "index_2049_gfx1151 requires wave32"
#endif
#if defined(__AMDGCN_WAVEFRONT_SIZE__) && (__AMDGCN_WAVEFRONT_SIZE__ != 32)
#error "index_2049_gfx1151 requires wave32"
#endif
#endif

namespace idx2049_gpu {

using u32 = uint32_t;

static_assert(idx2049::kBlockSize == 8u, "A37 block size is fixed at 8");

using idx2049::kBaselineLocalMax;
using idx2049::kBaselineTile;
using idx2049::kBlockSize;
using idx2049::kContextMax;
using idx2049::kInvalidArgument;
using idx2049::kNegInfBits;
using idx2049::kNonfinite;
using idx2049::kPad;
using idx2049::kShortlistBlocks;
using idx2049::kTopK;
using idx2049::kZeroKey;

constexpr unsigned kThreads = 256;
constexpr unsigned kWaves = kThreads / 32;
constexpr unsigned kTile = kBaselineTile;

__device__ __forceinline__ u32 sat_add_u32(u32 a, u32 b) {
    if (a == UINT32_MAX || b == UINT32_MAX) return UINT32_MAX;
    const u32 sum = a + b;
    return sum < a ? UINT32_MAX : sum;
}

__device__ __forceinline__ u32 bits(float x) { return __builtin_bit_cast(u32, x); }

__device__ __forceinline__ u32 score_key(float x) {
    const u32 u = bits(x);
    const u32 mag = u & 0x7fffffffu;
    if (u == kNegInfBits) return 0;
    if (mag >= 0x7f800000u) return kPad;
    if (!mag) return kZeroKey;
    return (u >> 31) ? ~u : (u ^ kZeroKey);
}

__device__ __forceinline__ bool matches(u32 key, u32 prefix, u32 shift) {
    return key && (key & (0xffffff00u << shift)) == prefix;
}

struct Cutoff {
    u32 key, rank;
};

__device__ __forceinline__ Cutoff select_bin(u32 low, u32 need, u32 count) {
    if (need == count) return {low ? low - 1u : 0u, 0u};
    return {low, need};
}

// Invalid (len > n) outranks nonfinite regardless of CTA race order.
__device__ __forceinline__ void reject(u32 *err, u32 code) {
    u32 old = atomicCAS(err, 0u, code);
    if (old == 0u || old == code) return;
    if (code == kInvalidArgument) {
        while (true) {
            const u32 prev = atomicCAS(err, old, code);
            if (prev == old || prev == code) return;
            old = prev;
        }
    }
}

__device__ __forceinline__ void sync_lds() {
#if defined(__HIPCC__)
    __work_group_barrier(__CLK_LOCAL_MEM_FENCE);
#else
    __syncthreads();
#endif
}

#if defined(__HIPCC__)
constexpr unsigned swizzle_xor(unsigned mask) { return 31u | (mask << 10); }
constexpr unsigned quad_xor(unsigned mask) { return mask == 2 ? 0x4eu : 0xb1u; }

template <unsigned Mask, class T>
__device__ __forceinline__ T exchange(T v) {
    static_assert(Mask == 1 || Mask == 2 || Mask == 4);
    auto u = __builtin_bit_cast(u32, v);
    if constexpr (Mask == 4)
        u = __builtin_amdgcn_ds_swizzle(u, swizzle_xor(Mask));
    else
        u = __builtin_amdgcn_update_dpp(0, u, quad_xor(Mask), 15, 15, true);
    return __builtin_bit_cast(T, u);
}
#else
template <unsigned Mask, class T>
inline T exchange(T v) {
    (void)Mask;
    return v;
}
#endif

__device__ __forceinline__ bool better_pair(u32 ka, u32 ia, u32 kb, u32 ib) {
    return ka != kb ? ka > kb : ia < ib;
}

// One wave computes four A37 eight-token block maxima without LDS.
__device__ __forceinline__ u32 seg8_max(u32 v) {
    u32 a = exchange<4>(v);
    if (a > v) v = a;
    a = exchange<2>(v);
    if (a > v) v = a;
    a = exchange<1>(v);
    if (a > v) v = a;
    return v;
}

struct PairBuf {
    u32 key[kTopK];
    u32 id[kTopK];
};

struct SelectShared {
    union Data {
        u32 bins[kWaves][256];
        PairBuf pairs;
    } data;
    u32 blocks[kShortlistBlocks];
    u32 own[256];
    u32 above[kWaves];
    u32 ties[kWaves];
    u32 state[4];
    u32 bad;
    u32 min_peak;
};

static_assert(sizeof(SelectShared) <= 32u * 1024u, "SelectShared exceeds 32 KiB");
static_assert(2u * sizeof(SelectShared) <= 64u * 1024u, "two CTAs exceed 64 KiB LDS");

struct SortShared {
    u32 key[kTopK];
    u32 id[kTopK];
};
static_assert(sizeof(SortShared) <= 32u * 1024u, "SortShared exceeds 32 KiB");

__device__ __forceinline__ u32 row_token_key(const float *row, u32 i, u32 eff, u32 *err) {
    if (i >= eff) return 0u;
    const u32 key = score_key(row[i]);
    if (key == kPad) {
        reject(err, kNonfinite);
        return 0u;
    }
    return key;
}

// ---------------------------------------------------------------------------
// Block maxima extractor. Grid: (ceil(n / 256), m); block: 256 threads.

__global__ __launch_bounds__(kThreads) void block_max_extract_kernel(
    const float *scores, u32 n, const u32 *lengths, u32 *block_max, u32 *err, u32 m) {
    const u32 r = blockIdx.y;
    if (r >= m) return;
    const u32 t = threadIdx.x;
    const u32 lane = t & 31u;
    const u32 len = lengths[r];
    const u32 eff = len < n ? len : n;
    if (!t && !blockIdx.x && len > n) reject(err, kInvalidArgument);
    const u32 n_blocks = (n + kBlockSize - 1u) / kBlockSize;
    const u32 tok = blockIdx.x * kThreads + t;
    u32 key = 0u;
    if (tok < eff) {
        key = score_key(scores[size_t(r) * n + tok]);
        if (key == kPad) reject(err, kNonfinite);
    }
    key = seg8_max(key);
    if ((lane & 7u) == 0u) {
        const u32 b = tok >> 3u;
        if (b < n_blocks) {
            const u32 pin = eff ? (eff - 1u) / kBlockSize : UINT32_MAX;
            block_max[size_t(r) * n_blocks + b] = (eff && b == pin) ? kPad : key;
        }
    }
}

// ---------------------------------------------------------------------------
// Generic CTA radix cutoff and wave-ballot scatter. Both operate on a stream
// indexed [0, width) in strictly ascending stream order across 8 wave chunks.

template <class KeyAt>
__device__ __forceinline__ void radix_cutoff(SelectShared &sh, u32 width, u32 limit, KeyAt key_at) {
    const u32 t = threadIdx.x;
    const u32 wave = t >> 5u;
    const u32 items = (width + kThreads - 1u) / kThreads;
    const u32 start = wave * items * 32u + (t & 31u);
    u32 prefix = 0u;
    u32 rank = width > limit ? limit : 0u;
    for (int sh_i = 24; sh_i >= 0 && rank; sh_i -= 8) {
        const u32 shift = static_cast<u32>(sh_i);
        for (u32 i = t; i < kWaves * 256u; i += kThreads)
            sh.data.bins[i >> 8u][i & 255u] = 0u;
        sync_lds();
        for (u32 j = 0; j < items; ++j) {
            const u32 i = start + (j << 5u);
            if (i < width) {
                const u32 k = key_at(i);
                if (matches(k, prefix, shift))
                    atomicAdd(&sh.data.bins[wave][(k >> shift) & 255u], 1u);
            }
        }
        sync_lds();
        {
            u32 own = 0u;
            const u32 b = t;
            for (u32 w = 0; w < kWaves; ++w) own = sat_add_u32(own, sh.data.bins[w][b]);
            sh.own[b] = own;
        }
        sync_lds();
        if (t == 0u) {
            u32 acc = 0u;
            bool found = false;
            for (int bin = 255; bin >= 0; --bin) {
                const u32 c = sh.own[bin];
                if (sat_add_u32(acc, c) >= rank) {
                    const Cutoff next =
                        select_bin(prefix | (static_cast<u32>(bin) << shift), rank - acc, c);
                    prefix = next.key;
                    rank = next.rank;
                    found = true;
                    break;
                }
                acc = sat_add_u32(acc, c);
            }
            if (!found) {
                prefix = 0u;
                rank = 0u;
            }
            sh.state[0] = prefix;
            sh.state[1] = rank;
        }
        sync_lds();
        prefix = sh.state[0];
        rank = sh.state[1];
    }
    if (t == 0u) {
        sh.state[0] = prefix;
        sh.state[1] = rank;
    }
    sync_lds();
}

template <class KeyAt, class Emit>
__device__ __forceinline__ u32 cta_scatter(SelectShared &sh, u32 width, KeyAt key_at, Emit emit) {
    const u32 t = threadIdx.x;
    const u32 wave = t >> 5u;
    const u32 lane = t & 31u;
    const u32 prefix = sh.state[0];
    const u32 rank = sh.state[1];
    const u32 items = (width + kThreads - 1u) / kThreads;
    const u32 start = wave * items * 32u + lane;
    u32 above = 0u, ties = 0u;
    for (u32 j = 0; j < items; ++j) {
        const u32 i = start + (j << 5u);
        const u32 k = i < width ? key_at(i) : 0u;
        above = sat_add_u32(above,
                            static_cast<u32>(__popc(static_cast<u32>(__ballot(k > prefix)))));
        ties = sat_add_u32(
            ties, static_cast<u32>(__popc(static_cast<u32>(__ballot(k && k == prefix)))));
    }
    if (lane == 0u) {
        sh.above[wave] = above;
        sh.ties[wave] = ties;
    }
    sync_lds();
    u32 prior_above = 0u, prior_ties = 0u, total_above = 0u, total_ties = 0u;
    for (u32 w = 0; w < kWaves; ++w) {
        const u32 a = sh.above[w];
        const u32 q = sh.ties[w];
        if (w < wave) {
            prior_above = sat_add_u32(prior_above, a);
            prior_ties = sat_add_u32(prior_ties, q);
        }
        total_above = sat_add_u32(total_above, a);
        total_ties = sat_add_u32(total_ties, q);
    }
    const u32 total_ties_kept = total_ties < rank ? total_ties : rank;
    const u32 total = sat_add_u32(total_above, total_ties_kept);
    u32 dst = sat_add_u32(prior_above, prior_ties < rank ? prior_ties : rank);
    u32 seen = prior_ties;
    const u32 lower = (1u << lane) - 1u;
    for (u32 j = 0; j < items; ++j) {
        const u32 i = start + (j << 5u);
        const u32 k = i < width ? key_at(i) : 0u;
        const bool tied = k && k == prefix;
        const u32 tie_mask = static_cast<u32>(__ballot(tied));
        const bool keep =
            k > prefix ||
            (tied && sat_add_u32(seen, static_cast<u32>(__popc(tie_mask & lower))) < rank);
        const u32 picks = static_cast<u32>(__ballot(keep));
        const u32 slot = sat_add_u32(dst, static_cast<u32>(__popc(picks & lower)));
        if (keep && i < width) emit(slot, i, k);
        seen = sat_add_u32(seen, static_cast<u32>(__popc(tie_mask)));
        dst = sat_add_u32(dst, static_cast<u32>(__popc(picks)));
    }
    sync_lds();
    return total;
}

__device__ __forceinline__ void bitonic_sort_pairs(u32 *keys, u32 *ids) {
    const u32 t = threadIdx.x;
    for (u32 k = 2u; k <= kTopK; k <<= 1u) {
        for (u32 j = k >> 1u; j > 0u; j >>= 1u) {
            for (u32 i = t; i < kTopK; i += kThreads) {
                const u32 ixj = i ^ j;
                if (ixj > i) {
                    const u32 ka = keys[i], kb = keys[ixj];
                    const u32 ia = ids[i], ib = ids[ixj];
                    const bool swap_it =
                        (i & k) == 0u ? better_pair(kb, ib, ka, ia) : better_pair(ka, ia, kb, ib);
                    if (swap_it) {
                        keys[i] = kb;
                        keys[ixj] = ka;
                        ids[i] = ib;
                        ids[ixj] = ia;
                    }
                }
            }
            sync_lds();
        }
    }
}

__device__ __forceinline__ void write_ranked_output(const u32 *keys, const u32 *ids,
                                                    const float *row_scores, u32 *out_idx,
                                                    float *out_scores) {
    const u32 t = threadIdx.x;
    for (u32 slot = t; slot < kTopK; slot += kThreads) {
        const u32 key = keys[slot];
        const u32 tok = ids[slot];
        out_idx[slot] = tok;
        u32 raw;
        if (!key) raw = kNegInfBits;
        else if (key == kZeroKey) raw = bits(row_scores[tok]);
        else if (key > kZeroKey) raw = key ^ kZeroKey;
        else raw = ~key;
        out_scores[slot] = __builtin_bit_cast(float, raw);
    }
}

template <class KeyAt>
__device__ __forceinline__ void cta_select_ordered(SelectShared &sh, u32 width, KeyAt key_at,
                                                   const float *row_scores, u32 *out_idx,
                                                   float *out_scores) {
    const u32 t = threadIdx.x;
    radix_cutoff(sh, width, kTopK, key_at);
    const u32 picked = cta_scatter(sh, width, key_at, [&](u32 slot, u32 i, u32 k) {
        sh.data.pairs.key[slot] = k;
        sh.data.pairs.id[slot] = i;
    });
    for (u32 i = sat_add_u32(picked, t); i < kTopK; i += kThreads) {
        sh.data.pairs.key[i] = 0u;
        sh.data.pairs.id[i] = UINT32_MAX;
    }
    sync_lds();
    bitonic_sort_pairs(sh.data.pairs.key, sh.data.pairs.id);
    write_ranked_output(sh.data.pairs.key, sh.data.pairs.id, row_scores, out_idx, out_scores);
}

// ---------------------------------------------------------------------------
// Single-CTA full selector (small shapes and shortlist error fallback).

__global__ __launch_bounds__(kThreads) void select_2048_full_cta_kernel(
    const float *scores, u32 n, const u32 *lengths, float *out_scores, u32 *out_indices,
    u32 *err, u32 m) {
    const u32 r = blockIdx.x;
    if (r >= m) return;
    __shared__ SelectShared sh;
    const u32 t = threadIdx.x;
    const u32 len = lengths[r];
    const u32 eff = len < n ? len : n;
    const float *row = scores + size_t(r) * n;
    if (!t && len > n) reject(err, kInvalidArgument);
    auto key_at = [&](u32 i) -> u32 {
        const u32 key = score_key(row[i]);
        if (key == kPad) {
            reject(err, kNonfinite);
            return 0u;
        }
        return key;
    };
    cta_select_ordered(sh, eff, key_at, row, out_indices + size_t(r) * kTopK,
                       out_scores + size_t(r) * kTopK);
}

// ---------------------------------------------------------------------------
// Exact A37 shortlist selector. One CTA per row.

__global__ __launch_bounds__(kThreads) void select_2048_shortlist_kernel(
    const float *scores, u32 n, const u32 *lengths, const u32 *block_max, float *out_scores,
    u32 *out_indices, u32 *err, u32 m) {
    const u32 r = blockIdx.x;
    if (r >= m) return;
    __shared__ SelectShared sh;
    const u32 t = threadIdx.x;
    const u32 len = lengths[r];
    const u32 eff = len < n ? len : n;
    const u32 n_blocks = (n + kBlockSize - 1u) / kBlockSize;
    const float *row = scores + size_t(r) * n;
    const u32 *row_peaks = block_max + size_t(r) * n_blocks;
    float *os = out_scores + size_t(r) * kTopK;
    u32 *oi = out_indices + size_t(r) * kTopK;

    if (!t) {
        if (len > n) reject(err, kInvalidArgument);
        sh.bad = 0u;
        sh.min_peak = UINT32_MAX;
    }
    if (!eff) {
        for (u32 i = t; i < kTopK; i += kThreads) {
            oi[i] = UINT32_MAX;
            os[i] = __builtin_bit_cast(float, kNegInfBits);
        }
        return;
    }
    sync_lds();
    const u32 pin = (eff - 1u) / kBlockSize;

    auto fallback_full = [&]() {
        auto full_key = [&](u32 i) -> u32 {
            const u32 key = score_key(row[i]);
            if (key == kPad) {
                reject(err, kNonfinite);
                return 0u;
            }
            return key;
        };
        cta_select_ordered(sh, eff, full_key, row, oi, os);
    };

    auto peak_at = [&](u32 i) -> u32 {
        if (i == pin) return kPad;
        const u32 key = row_peaks[i];
        if (key == kPad) atomicCAS(&sh.bad, 0u, 1u);
        return key;
    };
    radix_cutoff(sh, n_blocks, kShortlistBlocks, peak_at);
    if (sh.bad) {
        fallback_full();
        return;
    }
    const u32 sel_count = cta_scatter(
        sh, n_blocks, peak_at, [&](u32 slot, u32 i, u32 k) {
            sh.blocks[slot] = i;
            if (i != pin) atomicMin(&sh.min_peak, k);
        });
    if (sh.bad || sel_count == 0u || sel_count > kShortlistBlocks ||
        sh.blocks[sel_count - 1u] != pin) {
        fallback_full();
        return;
    }

    const u32 full_blocks = sel_count - 1u;
    const u32 full_span = full_blocks * kBlockSize;
    const u32 tail_span = eff - pin * kBlockSize;
    const u32 cand_count = full_span + tail_span;
    const u32 tau = sel_count == kShortlistBlocks ? sh.min_peak : 0u;

    auto token_at = [&](u32 ci) -> u32 {
        if (ci >= cand_count) return 0u;
        u32 tok;
        if (ci < full_span) {
            const u32 bslot = ci >> 3u;
            tok = (sh.blocks[bslot] << 3u) | (ci & (kBlockSize - 1u));
        } else {
            tok = (pin << 3u) + (ci - full_span);
        }
        const u32 key = score_key(row[tok]);
        if (key == kPad) {
            reject(err, kNonfinite);
            atomicCAS(&sh.bad, 0u, 1u);
            return 0u;
        }
        if (tau && key < tau) return 0u;
        return key;
    };

    radix_cutoff(sh, cand_count, kTopK, token_at);
    if (sh.bad) {
        fallback_full();
        return;
    }
    const u32 picked = cta_scatter(sh, cand_count, kTopK, token_at,
                                   [&](u32 slot, u32 ci, u32 k) {
                                       u32 tok;
                                       if (ci < full_span) {
                                           const u32 bslot = ci >> 3u;
                                           tok = (sh.blocks[bslot] << 3u) |
                                                 (ci & (kBlockSize - 1u));
                                       } else {
                                           tok = (pin << 3u) + (ci - full_span);
                                       }
                                       sh.data.pairs.key[slot] = k;
                                       sh.data.pairs.id[slot] = tok;
                                   });
    if (sh.bad) {
        fallback_full();
        return;
    }
    for (u32 i = sat_add_u32(picked, t); i < kTopK; i += kThreads) {
        sh.data.pairs.key[i] = 0u;
        sh.data.pairs.id[i] = UINT32_MAX;
    }
    sync_lds();
    bitonic_sort_pairs(sh.data.pairs.key, sh.data.pairs.id);
    write_ranked_output(sh.data.pairs.key, sh.data.pairs.id, row, oi, os);
}

// ---------------------------------------------------------------------------
// Production-matched full-scan radix baseline for n > kBaselineLocalMax.
// Scratch layout per row: 2 header words + tiles * 256 histogram words.

__global__ void baseline_histogram_kernel(const float *scores, u32 n, const u32 *lengths,
                                          u32 *scratch, u32 shift, u32 *err, u32 m) {
    const u32 r = blockIdx.y;
    if (r >= m) return;
    const u32 tiles = (n + kTile - 1u) / kTile;
    const u32 stride = 2u + tiles * 256u;
    u32 *state = scratch + size_t(r) * stride;
    if (shift != 24u && !state[1]) return;
    const u32 t = threadIdx.x;
    const u32 len = lengths[r];
    const u32 eff = len < n ? len : n;
    if (!t && !blockIdx.x && len > n) reject(err, kInvalidArgument);
    const u32 prefix = shift == 24u ? 0u : state[0];
    __shared__ u32 bins[256];
    bins[t] = 0u;
    sync_lds();
    const float *row = scores + size_t(r) * n;
    for (u32 j = t; j < kTile; j += kThreads) {
        const u32 i = blockIdx.x * kTile + j;
        if (i < n) {
            const u32 key = row_token_key(row, i, eff, err);
            if (matches(key, prefix, shift)) atomicAdd(&bins[(key >> shift) & 255u], 1u);
        }
    }
    sync_lds();
    state[2u + 256u * blockIdx.x + t] = bins[t];
}

__global__ void baseline_cutoff_kernel(u32 *scratch, u32 n, u32 shift, u32 m) {
    const u32 r = blockIdx.x;
    if (r >= m) return;
    const u32 tiles = (n + kTile - 1u) / kTile;
    const u32 stride = 2u + tiles * 256u;
    u32 *state = scratch + size_t(r) * stride;
    const u32 rank = shift == 24u ? kTopK : state[1];
    if (!rank) return;
    const u32 t = threadIdx.x;
    const u32 prefix = shift == 24u ? 0u : state[0];
    u32 count = 0u;
    for (u32 i = 0; i < tiles; ++i) count = sat_add_u32(count, state[2u + 256u * i + t]);
    __shared__ u32 suffix[256];
    for (u32 step = 1u; step < 256u; step <<= 1u) {
        suffix[t] = count;
        sync_lds();
        if (t + step < 256u) count = sat_add_u32(count, suffix[t + step]);
        sync_lds();
    }
    suffix[t] = count;
    sync_lds();
    const u32 above = t == 255u ? 0u : suffix[t + 1u];
    if (above < rank && count >= rank) {
        const Cutoff next =
            select_bin(prefix | (t << shift), rank - above, count - above);
        state[0] = next.key;
        state[1] = next.rank;
    } else if (!t && count < rank) {
        state[0] = 0u;
        state[1] = 0u;
    }
}

__global__ void baseline_count_tiles_kernel(const float *scores, u32 n, const u32 *lengths,
                                            u32 *scratch, u32 *err, u32 m) {
    const u32 r = blockIdx.y;
    if (r >= m) return;
    const u32 tiles = (n + kTile - 1u) / kTile;
    const u32 stride = 2u + tiles * 256u;
    u32 *state = scratch + size_t(r) * stride;
    const u32 threshold = state[0];
    const u32 len = lengths[r];
    const u32 eff = len < n ? len : n;
    const float *row = scores + size_t(r) * n;
    const u32 lane = threadIdx.x;
    u32 above = 0u, equal = 0u;
    for (u32 start = blockIdx.x * kTile; start < (blockIdx.x + 1u) * kTile; start += 32u) {
        const u32 i = start + lane;
        const u32 key = row_token_key(row, i, eff, err);
        above = sat_add_u32(
            above, static_cast<u32>(__popc(static_cast<u32>(__ballot(key > threshold)))));
        equal = sat_add_u32(
            equal, static_cast<u32>(__popc(static_cast<u32>(__ballot(key && key == threshold)))));
    }
    if (!lane) {
        state[2u + 2u * blockIdx.x] = above;
        state[2u + 2u * blockIdx.x + 1u] = equal;
    }
}

__global__ void baseline_tile_offsets_kernel(u32 *scratch, u32 n, u32 *out_indices, u32 m) {
    const u32 r = blockIdx.x;
    if (r >= m) return;
    const u32 tiles = (n + kTile - 1u) / kTile;
    const u32 stride = 2u + tiles * 256u;
    u32 *state = scratch + size_t(r) * stride;
    const u32 rank = state[1];
    const u32 lane = threadIdx.x;
    u32 prior = 0u, ties = 0u;
    for (u32 base = 0; base < tiles; base += 32u) {
        const u32 i = base + lane;
        const u32 j = 2u + 2u * i;
        const u32 a = i < tiles ? state[j] : 0u;
        const u32 b = i < tiles ? state[j + 1u] : 0u;
        u32 x = a, y = b;
        for (u32 d = 1u; d < 32u; d <<= 1u) {
            const u32 ax = __shfl_up(x, d, 32);
            const u32 by = __shfl_up(y, d, 32);
            if (lane >= d) {
                x = sat_add_u32(x, ax);
                y = sat_add_u32(y, by);
            }
        }
        if (i < tiles) {
            const u32 local_above = x - a;
            const u32 ties_before = sat_add_u32(ties, y - b);
            state[j] = sat_add_u32(sat_add_u32(prior, local_above),
                                   ties_before < rank ? ties_before : rank);
            state[j + 1u] = ties_before;
        }
        prior = sat_add_u32(prior, __shfl(x, 31, 32));
        ties = sat_add_u32(ties, __shfl(y, 31, 32));
    }
    const u32 kept = sat_add_u32(prior, ties < rank ? ties : rank);
    u32 *out = out_indices + size_t(r) * kTopK;
    for (u32 i = sat_add_u32(kept, lane); i < kTopK; i += 32u) out[i] = UINT32_MAX;
}

__global__ void baseline_scatter_tiles_kernel(const float *scores, u32 n, const u32 *lengths,
                                              u32 *scratch, u32 *out_indices, u32 *err, u32 m) {
    const u32 r = blockIdx.y;
    if (r >= m) return;
    const u32 tiles = (n + kTile - 1u) / kTile;
    const u32 stride = 2u + tiles * 256u;
    u32 *state = scratch + size_t(r) * stride;
    const u32 threshold = state[0];
    const u32 rank = state[1];
    const u32 j = 2u + 2u * blockIdx.x;
    u32 written = state[j];
    u32 seen = state[j + 1u];
    const u32 lane = threadIdx.x;
    const u32 lower = (1u << lane) - 1u;
    const u32 len = lengths[r];
    const u32 eff = len < n ? len : n;
    const float *row = scores + size_t(r) * n;
    u32 *out = out_indices + size_t(r) * kTopK;
    for (u32 start = blockIdx.x * kTile; start < (blockIdx.x + 1u) * kTile; start += 32u) {
        const u32 i = start + lane;
        const u32 key = row_token_key(row, i, eff, err);
        const u32 tie_mask = static_cast<u32>(__ballot(key && key == threshold));
        const bool keep =
            key > threshold ||
            (key && key == threshold &&
             sat_add_u32(seen, static_cast<u32>(__popc(tie_mask & lower))) < rank);
        const u32 picks = static_cast<u32>(__ballot(keep));
        const u32 dst = sat_add_u32(written, static_cast<u32>(__popc(picks & lower)));
        if (keep && i < eff) out[dst] = i;
        seen = sat_add_u32(seen, static_cast<u32>(__popc(tie_mask)));
        written = sat_add_u32(written, static_cast<u32>(__popc(picks)));
    }
}

__global__ __launch_bounds__(kThreads) void baseline_sort_kernel(
    const float *scores, u32 n, u32 *out_indices, float *out_scores, u32 m) {
    const u32 r = blockIdx.x;
    if (r >= m) return;
    __shared__ SortShared sh;
    const u32 t = threadIdx.x;
    const float *row = scores + size_t(r) * n;
    u32 *oi = out_indices + size_t(r) * kTopK;
    float *os = out_scores + size_t(r) * kTopK;
    for (u32 slot = t; slot < kTopK; slot += kThreads) {
        const u32 id = oi[slot];
        u32 key = 0u;
        if (id != UINT32_MAX) {
            const u32 k = score_key(row[id]);
            key = k == kPad ? 0u : k;
        }
        sh.key[slot] = key;
        sh.id[slot] = id;
    }
    sync_lds();
    bitonic_sort_pairs(sh.key, sh.id);
    write_ranked_output(sh.key, sh.id, row, oi, os);
}

// ---------------------------------------------------------------------------
// Launchers.

inline hipError_t launched() { return hipGetLastError(); }

inline hipError_t launch_block_max_extract(hipStream_t stream, const float *scores, u32 n,
                                           const u32 *lengths, u32 *block_max, u32 *err, u32 m) {
    if (!m || m > 65535u || !n || n > kContextMax || !scores || !lengths || !block_max || !err)
        return hipErrorInvalidValue;
    const dim3 grid((n + kThreads - 1u) / kThreads, m);
    block_max_extract_kernel<<<grid, kThreads, 0, stream>>>(scores, n, lengths, block_max, err, m);
    return launched();
}

inline hipError_t launch_select_2048_full(hipStream_t stream, const float *scores, u32 n,
                                          const u32 *lengths, float *out_scores, u32 *out_indices,
                                          u32 *err, u32 *scratch, u32 m) {
    if (!m || m > 65535u || !n || n > kContextMax || !scores || !lengths || !out_scores ||
        !out_indices || !err)
        return hipErrorInvalidValue;
    if (n <= kBaselineLocalMax) {
        select_2048_full_cta_kernel<<<dim3(m), kThreads, 0, stream>>>(
            scores, n, lengths, out_scores, out_indices, err, m);
        return launched();
    }
    if (!scratch) return hipErrorInvalidValue;
    const u32 tiles = (n + kTile - 1u) / kTile;
    const dim3 grid(tiles, m);
    const dim3 rows(m);
    for (int sh_i = 24; sh_i >= 0; sh_i -= 8) {
        const u32 shift = static_cast<u32>(sh_i);
        baseline_histogram_kernel<<<grid, kThreads, 0, stream>>>(scores, n, lengths, scratch,
                                                                 shift, err, m);
        hipError_t e = launched();
        if (e != hipSuccess) return e;
        baseline_cutoff_kernel<<<rows, kThreads, 0, stream>>>(scratch, n, shift, m);
        e = launched();
        if (e != hipSuccess) return e;
    }
    baseline_count_tiles_kernel<<<grid, 32, 0, stream>>>(scores, n, lengths, scratch, err, m);
    hipError_t e = launched();
    if (e != hipSuccess) return e;
    baseline_tile_offsets_kernel<<<rows, 32, 0, stream>>>(scratch, n, out_indices, m);
    e = launched();
    if (e != hipSuccess) return e;
    baseline_scatter_tiles_kernel<<<grid, 32, 0, stream>>>(scores, n, lengths, scratch,
                                                           out_indices, err, m);
    e = launched();
    if (e != hipSuccess) return e;
    baseline_sort_kernel<<<rows, kThreads, 0, stream>>>(scores, n, out_indices, out_scores, m);
    return launched();
}

inline hipError_t launch_select_2048_shortlist(hipStream_t stream, const float *scores, u32 n,
                                               const u32 *lengths, const u32 *block_max,
                                               float *out_scores, u32 *out_indices, u32 *err,
                                               u32 m) {
    if (!m || m > 65535u || !n || n > kContextMax || !scores || !lengths || !block_max ||
        !out_scores || !out_indices || !err)
        return hipErrorInvalidValue;
    select_2048_shortlist_kernel<<<dim3(m), kThreads, 0, stream>>>(
        scores, n, lengths, block_max, out_scores, out_indices, err, m);
    return launched();
}

inline hipError_t launch_select_2048_e2e(hipStream_t stream, const float *scores, u32 n,
                                         const u32 *lengths, u32 *block_max, float *out_scores,
                                         u32 *out_indices, u32 *err, u32 m) {
    hipError_t e = launch_block_max_extract(stream, scores, n, lengths, block_max, err, m);
    if (e != hipSuccess) return e;
    return launch_select_2048_shortlist(stream, scores, n, lengths, block_max, out_scores,
                                        out_indices, err, m);
}

} // namespace idx2049_gpu
