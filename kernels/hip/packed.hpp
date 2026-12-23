#pragma once
#include "formats.hpp"
#include "halomesh_kernels.h"
#include <stddef.h>

namespace hm {
#ifdef __HIPCC__
#define HM_PACK __host__ __device__ __forceinline__
#else
#define HM_PACK inline
#endif

template <class T> HM_PACK T patch(T value, unsigned bit, hm_exceptions e, const T *values) {
    if (!(e.mask & bit)) return value;
    size_t pos = size_t(e.base) + __builtin_popcount(e.mask & (bit - 1));
    return values[pos];
}
HM_PACK uint8_t scale2(hm_scales2 s, size_t i) {
    unsigned code = s.codes[i / 16] >> (2 * (i % 16)) & 3;
    uint8_t raw = s.lut >> (code * 8);
    return s.pages
               ? patch(raw, 1u << (i % 32), s.exceptions[s.pages[i / 1024] + i / 32 % 32], s.values)
               : raw;
}
HM_PACK unsigned indexed_row(const unsigned *ids, unsigned out, unsigned total) {
    unsigned row = ids ? ids[out] : out;
    return row < total ? row : UINT32_MAX;
}

struct ZipBlock {
    unsigned a, b, c, base;
};
HM_PACK ZipBlock zip_block(hm_zip3 w, size_t block) {
    auto p = w.planes + 3 * block;
    return {p[0], p[1], p[2], w.prefix[block]};
}

using ZipStrip = hm_bf16 __attribute__((vector_size(16)));

// Read backwards from the end of this strip's escapes. A forward
// eight-byte load could cross the end of the allocation on the last row.
HM_PACK uint64_t escape_bytes(const uint8_t *data, size_t start, unsigned count) {
    size_t end = start + count;
    uint64_t word = 0;
    if (end >= 8) {
        __builtin_memcpy(&word, data + (end - 8), 8);
        return word >> (8 * (8 - count));
    }
    // The first seven escapes may have fewer than eight readable bytes.
    if (count & 4) __builtin_memcpy(&word, data + start, 4);
    if (count & 2) {
        uint16_t pair;
        __builtin_memcpy(&pair, data + start + (count & 4), 2);
        word |= uint64_t(pair) << (8 * (count & 4));
    }
    if (count & 1) word |= uint64_t(data[end - 1]) << (8 * (count - 1));
    return word;
}

HM_PACK ZipStrip unzip8(hm_zip3 w, ZipBlock p, size_t i, uint64_t sign_mantissa) {
    unsigned out[4];
    unsigned mask = p.a & p.b & p.c, offset = i % 32;
    unsigned hits = (mask >> offset) & 255;
    uint64_t escapes = 0;
    if (hits) {
        size_t start = size_t(p.base) + __builtin_popcount(mask & ((1u << offset) - 1));
        escapes = escape_bytes(w.exponents, start, __builtin_popcount(hits));
    }
#ifdef __HIPCC__
#pragma unroll
#endif
    for (unsigned h = 0; h < 2; ++h) {
        unsigned shift = offset + 4 * h;
        // Bits 0..3 land at 0,8,16,24. Clearing the low bit of code 7
        // bounds every byte sum by 249 + 6, even before patching escapes.
        auto spread = [&](unsigned plane) {
            return (((plane >> shift) & 15) * 0x00204081u) & 0x01010101u;
        };
        unsigned codes = spread(p.a & ~mask) | (spread(p.b) << 1) | (spread(p.c) << 2);
        unsigned e = w.first * 0x01010101u + codes;
        if (hits) {
            // Multiplying the expanded hit bits by a prefix of ones
            // gives each byte its index among the escaped exponents.
            unsigned bits = spread(mask), select = bits * 255;
            unsigned rank = bits * 0x01010100u;
            unsigned pick = (0x03020100u & ~select) | ((0x04040404u + rank) & select);
            unsigned skip = h ? __builtin_popcount(hits & 15) : 0;
            e = perm(unsigned(escapes >> (skip * 8)), e, pick);
        }
        unsigned sm = sign_mantissa >> (32 * h);
        unsigned lo = (sm & 0x7f7f7f7fu) | ((e << 7) & 0x80808080u);
        unsigned hi = (sm & 0x80808080u) | ((e >> 1) & 0x7f7f7f7fu);
        out[2 * h] = perm(hi, lo, 0x05010400);
        out[2 * h + 1] = perm(hi, lo, 0x07030602);
    }
    return __builtin_bit_cast(ZipStrip, out);
}
HM_PACK ZipStrip unzip8(hm_zip3 w, ZipBlock p, size_t i) {
    uint64_t sm;
    __builtin_memcpy(&sm, w.sign_mantissa + i, sizeof(sm));
    return unzip8(w, p, i, sm);
}
HM_PACK hm_bf16 unzip(hm_zip3 w, size_t i) {
    return unzip8(w, zip_block(w, i / 32), i & ~size_t(7))[i % 8];
}
inline bool valid_mode(hm_mode_a w, unsigned n, unsigned k) {
    if (w.rank != 32 || w.scale != 1.f) return false;
    if (!w.pages)
        return !w.exceptions && !w.values && !w.page_count && !w.exception_count && !w.value_count;
    return w.exceptions && w.values && w.page_count >= (size_t(n) * k + 1023) / 1024 &&
           w.exception_count >= 32 && w.value_count;
}
HM_PACK hm_bf16 merged(hm_mode_a w, unsigned row, unsigned col, unsigned k) {
    size_t i = size_t(row) * k + col;
    float delta = 0;
#ifdef __HIPCC__
#pragma unroll
#endif
    for (int j = 0; j < 32; j++) delta = fmaf(w.b[row * 32 + j], w.a[size_t(j) * k + col], delta);
    float base = fp8(w.base.data[i]) * scale(w.base.scales[size_t(row / 32) * (k / 32) + col / 32]);
    auto value = bf16(base + delta);
    if ((value & 0x7f80) == 0x7f80) return value;
    if (!w.pages) return value;
    size_t page = w.pages[i / 1024];
    if (page + 32 > w.exception_count) return 0x7fc0;
    hm_exceptions e = w.exceptions[page + i / 32 % 32];
    // The last value is a sentinel, never a patch. NaN propagates to store's error flag.
    if (size_t(e.base) + __builtin_popcount(e.mask) >= w.value_count) return 0x7fc0;
    return patch(value, 1u << (i % 32), e, w.values);
}
// A half-wave writes sixteen strips, eight per K64 half. The low
// three strip bits permute the eight groups of four LDS banks.
HM_PACK unsigned prefill_row(unsigned row, unsigned strip) {
    return row ^ (strip & 7);
}

// Narrow raw projections favor the K32 panel. Compressed weights still
// benefit from cooperative expansion at the same output width.
inline bool wide_prefill(bool zip, unsigned m, unsigned n, unsigned k) {
    return zip ? k >= 2048 || (m >= 128 && k >= 128) : k >= 2048 && n >= 2048;
}

// Logical offsets count channels. Eight aligned channels share one
// UE8M0 scale and stay within the same 528-byte attention record.
using AttentionStrip = hm_bf16 __attribute__((vector_size(16)));
HM_PACK AttentionStrip attention_strip(const uint8_t *src, size_t i) {
    const uint8_t *head = src + i / 512 * HM_WINDOW_BYTES;
    float s = scale(head[512 + i % 512 / 32]);
    uint64_t codes;
    __builtin_memcpy(&codes, head + i % 512, sizeof(codes));
    AttentionStrip values;
#ifdef __HIPCC__
#pragma unroll
#endif
    for (unsigned j = 0; j < 8; ++j)
        values[j] = bf16(fp8(uint8_t(codes >> (8 * j))) * s);
    return values;
}
#undef HM_PACK
} // namespace hm
