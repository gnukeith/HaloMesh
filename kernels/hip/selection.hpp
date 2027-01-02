#pragma once
#include "formats.hpp"
#include "occupancy.hpp"
#include "halomesh_kernels.h"

namespace hm {
#ifdef __HIPCC__
#define HM_SELECT __host__ __device__ __forceinline__
#else
#define HM_SELECT inline
#endif
constexpr unsigned tile = 1024;
// Split a long row between token and block rankings. Bound the resident
// cooperative grid directly from gfx11 ceil24 VGPR + LDS occupancy rather
// than a hardcoded constant or hipOccupancyMaxActiveBlocksPerMultiprocessor.
struct SelectionGrid {
    unsigned tokens, blocks, items;
};
inline SelectionGrid selection_grid(unsigned m, unsigned n, unsigned wgps,
                                    unsigned vgprs = kSelectLocalCoopVgpr,
                                    unsigned lds_bytes = kSelectLocalCoopLds) {
    unsigned per_wgp = wgs_per_wgp(vgprs, lds_bytes, 256u);
    unsigned budget = m ? (per_wgp * wgps) / m : 0u;
    if (budget < 3) return {1, 1, 0};
    for (unsigned items = 16; items <= 64; items *= 4) {
        unsigned capacity = 256 * items;
        unsigned tokens = (n + capacity - 1) / capacity;
        unsigned blocks = (tokens + 7) / 8;
        if (tokens + blocks <= budget) return {tokens, blocks, items};
    }
    unsigned blocks = (budget + 8) / 9;
    return {budget - blocks, blocks, 0};
}
HM_SELECT unsigned score_width(unsigned n, bool compact) {
    return compact && n > HM_CANDIDATE_KEYS ? unsigned(HM_CANDIDATE_KEYS) : n;
}
HM_SELECT unsigned position(const unsigned *blocks, unsigned i) {
    if (!blocks) return i;
    unsigned b = blocks[i / 8];
    return b < HM_CONTEXT_MAX / 8 ? b * 8 + i % 8 : UINT32_MAX;
}
// Zero excludes a position. UINT32_MAX denotes an invalid token score
// or, after validation, the pinned block. Canonicalize both signs of zero.
HM_SELECT unsigned score_key(float x) {
    unsigned u = bits(x), mag = u & 0x7fffffffu;
    if (u == 0xff800000u) return 0;
    if (mag >= 0x7f800000u) return UINT32_MAX;
    if (!mag) return 0x80000000u;
    return u >> 31 ? ~u : u ^ 0x80000000u;
}
HM_SELECT bool matches(unsigned key, unsigned prefix, unsigned shift) {
    return key && (key & (0xffffff00u << shift)) == prefix;
}
struct Cutoff {
    unsigned key, rank;
};
// A complete bin accepts every key at or above its lower bound. Encode
// that with a strict comparison and no ties. Zero always excludes padding.
HM_SELECT Cutoff select_bin(unsigned low, unsigned need, unsigned count) {
    if (need == count) return {low ? low - 1 : 0, 0};
    return {low, need};
}
HM_SELECT unsigned emitted_key(unsigned high, unsigned block, unsigned len) {
    return len && block == (len - 1) / 8 ? UINT32_MAX : high;
}
// A local pass has at most 16384 scores, so both counts fit in one word.
HM_SELECT unsigned winner_count(unsigned key, unsigned cutoff) {
    return key > cutoff ? 1u : (key && key == cutoff ? 1u << 16 : 0u);
}
// A streaming wave can see 65536 ties, but later waves only need to
// know how many are still eligible. Sixteen ranks of 2048 fit in 16 bits.
HM_SELECT unsigned wave_winners(unsigned above, unsigned tied, unsigned rank) {
    return above | ((tied < rank ? tied : rank) << 16);
}
HM_SELECT unsigned kept_before(unsigned count, unsigned rank) {
    unsigned ties = count >> 16;
    return (count & 65535u) + (ties < rank ? ties : rank);
}
HM_SELECT unsigned block_key(const float *x, unsigned i, unsigned len) {
    if (len && i == (len - 1) / 8) return UINT32_MAX;
    unsigned high = 0;
    for (unsigned j = 8 * i; j < 8 * i + 8 && j < len; ++j) {
        unsigned key = score_key(x[j]);
        if (high < key) high = key;
    }
    return high;
}
// Pack 3-bit route slots in ascending expert ID order. Failing to
// select topk distinct IDs rejects duplicates and out-of-range entries.
HM_SELECT unsigned expert_order(const unsigned *ids, unsigned experts, unsigned topk = 6) {
    unsigned order = 0, next = 0;
    for (unsigned i = 0; i < topk; i++) {
        unsigned id = experts, slot = 0;
        for (unsigned j = 0; j < topk; j++)
            if (ids[j] >= next && ids[j] < id) {
                id = ids[j];
                slot = j;
            }
        if (id == experts) return UINT32_MAX;
        order |= slot << (3 * i);
        next = id + 1;
    }
    return order;
}
#undef HM_SELECT
} // namespace hm
