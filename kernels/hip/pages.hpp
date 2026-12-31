#pragma once
#include "formats.hpp"
#include "halomesh_kernels.h"

namespace hm {
#ifdef __HIPCC__
#define HM_PAGE __host__ __device__ __forceinline__
#else
#define HM_PAGE inline
#endif
static_assert(HM_PAGE_ROWS * HM_LATENT_BYTES == HM_PAGE_KEY_OFFSET);
static_assert(HM_PAGE_KEY_OFFSET + HM_PAGE_ROWS * HM_KEY_BYTES == HM_KV_PAGE_BYTES);

inline unsigned attention_keys(unsigned m, unsigned heads) {
    if (heads < 16) return 0;
    return m >= 16 ? 16 : 32;
}

// A 16-byte LDS read spans eight consecutive keys. Offset each head's
// strip to a different group of four banks without permuting its keys.
HM_PAGE unsigned attention_probability(unsigned head, unsigned key) {
    return key ^ ((head & 7) << 3);
}
HM_PAGE unsigned attention_slice(unsigned wave, unsigned half, unsigned i) {
    return 128 * (wave % 4) + 32 * i + 16 * half;
}

HM_PAGE float attention_denom(float previous, float change, const float *probability) {
    // Keep the first multiply-add fused as in attention_heads. A separate
    // multiplication can flip a BF16 midpoint after normalization.
    float sum = fmaf(previous, change, probability[0]);
#ifdef __HIPCC__
#pragma unroll
#endif
    for (unsigned i = 1; i < 64; ++i) sum += probability[i];
    return sum;
}

HM_PAGE bool same_attention_keys(hm_attention p, unsigned row, unsigned t, unsigned step) {
    if (!p.kv || (row ^ 1) >= p.m) return false;
    auto *a = p.indices + size_t(row) * p.width;
    auto *b = p.indices + size_t(row ^ 1) * p.width;
    for (unsigned i = t; i < p.width; i += step)
        if (a[i] != b[i]) return false;
    return true;
}

HM_PAGE TilePosition attention_group(unsigned row, unsigned first, unsigned pack, bool shared) {
    // Transpose the 2x2 grid of query rows and 16-head groups only when
    // both rows use the same keys in the same order, including padding.
    if (shared) return {(row & ~1u) + pack, first + 16 * (row & 1u)};
    return {row, first + 16 * pack};
}

// Opt-in direct-feed: kv rows remain the shared window bank, while selected
// compressed rows are tagged with (page, row-in-page) and decoded in-tile.
HM_PAGE bool attention_direct(hm_attention p) { return p.kv && p.pages.data; }
HM_PAGE const uint8_t *direct_latent(hm_attention p, int k) {
    unsigned page = unsigned(k & ~HM_DIRECT_GROUP) >> 9;
    unsigned rp = unsigned(k) & HM_DIRECT_ROW_MASK;
    return p.pages.data + size_t(page) * HM_KV_PAGE_BYTES + size_t(rp) * HM_LATENT_BYTES;
}

// n bounds a shared cache index. Only the index list has a per-query stride.
HM_PAGE int attention_index(hm_attention p, unsigned r, unsigned i) {
    int k = p.indices[size_t(r) * p.width + i];
    if (attention_direct(p)) {
        if (k == -1) return -1;
        if (k >= HM_DIRECT_GROUP) {
            unsigned page = unsigned(k & ~HM_DIRECT_GROUP) >> 9;
            unsigned rp = unsigned(k) & HM_DIRECT_ROW_MASK;
            return page < p.pages.page_count && rp < HM_PAGE_ROWS ? k : -2;
        }
        if (k < 0 || k >= int(p.n)) return -2;
        if (p.tree && unsigned(k) >= p.tree_start &&
            !(p.tree[r] & (1u << (unsigned(k) - p.tree_start))))
            return -1;
        return k;
    }
    if (k < -1 || k >= int(p.n)) return -2;
    if (k >= 0 && p.tree && unsigned(k) >= p.tree_start &&
        !(p.tree[r] & (1u << (unsigned(k) - p.tree_start))))
        return -1;
    return k;
}

// Two consecutive KV rows each hold an adjacent pair of BF16 channels.
HM_PAGE BfPairs attention_channels(unsigned first, unsigned second) {
    return {perm(second, first, 0x05040100), perm(second, first, 0x07060302)};
}

struct PageRow {
    size_t latent, key;
};
inline bool valid_pages(hm_kv_pages p) {
    return p.data && !(uintptr_t(p.data) % 2) && p.table && !(uintptr_t(p.table) % 4) &&
           p.page_count && p.table_stride && p.source <= HM_SOURCE_20;
}
HM_PAGE unsigned ratio(hm_kv_pages p) { return p.source == HM_SOURCE_20 ? 1 : 2; }
HM_PAGE bool complete(hm_kv_pages p, unsigned pos) {
    return pos < HM_CONTEXT_MAX && (pos + 1) % ratio(p) == 0;
}
HM_PAGE bool locate(hm_kv_pages p, unsigned r, unsigned group, PageRow &out) {
    unsigned rows = HM_PAGE_TOKENS / ratio(p);
    unsigned logical = group / rows;
    if (logical >= p.table_stride || logical >= HM_CONTEXT_MAX / HM_PAGE_TOKENS) return false;
    unsigned page = p.table[size_t(r) * p.table_stride + logical];
    if (page >= p.page_count) return false;
    unsigned i = 64 * p.source + group % rows;
    size_t base = size_t(page) * HM_KV_PAGE_BYTES;
    out = {base + i * HM_LATENT_BYTES, base + HM_PAGE_KEY_OFFSET + i * HM_KEY_BYTES};
    return true;
}
HM_PAGE hm_bf16 latent_value(const uint8_t *row, unsigned d) {
    float s = fp8(row[256 + d / 16]);
    if (!(s > 0.f)) return 0x7fc0;
    return bf16(fp4(row[d / 2] >> (4 * (d % 2))) * s);
}
#undef HM_PAGE
} // namespace hm
