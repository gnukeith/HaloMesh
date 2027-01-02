#pragma once
#include "formats.hpp"
#include "halomesh_kernels.h"
#include "variants.hpp"
#include <stddef.h>

namespace hm {
#ifdef __HIPCC__
#define HM_PACK __host__ __device__ __forceinline__
// Only single-pass weight reads use this policy. Buffer variants are
// admitted only when all offsets fit in the resource's 32-bit byte range.
template <bench::Load Policy, class T>
__device__ __forceinline__ T weight_load(const void *base, size_t offset) {
    static_assert(sizeof(T) == 4 || sizeof(T) == 8 || sizeof(T) == 16);
    using enum bench::Load;
    auto *src = static_cast<const uint8_t *>(base) + offset;
    if constexpr (Policy == normal) {
        T value;
        __builtin_memcpy(&value, src, sizeof(value));
        return value;
    } else if constexpr (Policy == nt) {
        return __builtin_nontemporal_load(reinterpret_cast<const T *>(src));
    } else {
        static_assert(Policy == slc || Policy == slc_dlc);
        // RDNA 3.5 ISA tables 42, 46, 47. Raw byte bounds, stride zero,
        // valid 32_UINT format. The opcode supplies the actual load width.
        constexpr unsigned flags = (3u << 28) | (20u << 12);
        constexpr unsigned cache = Policy == slc ? 2 : 6;
        auto resource = __builtin_amdgcn_make_buffer_rsrc(const_cast<void *>(base), 0,
                                                         UINT32_MAX, flags);
        if constexpr (sizeof(T) == 16)
            return __builtin_bit_cast(T, __builtin_amdgcn_raw_buffer_load_b128(resource, offset, 0, cache));
        else if constexpr (sizeof(T) == 8)
            return __builtin_bit_cast(T, __builtin_amdgcn_raw_buffer_load_b64(resource, offset, 0, cache));
        else
            return __builtin_bit_cast(T, __builtin_amdgcn_raw_buffer_load_b32(resource, offset, 0, cache));
    }
}
#else
#define HM_PACK inline
#endif

HM_PACK float dense_sum(const float (&acc)[4]) {
    return (acc[0] + acc[1]) + (acc[2] + acc[3]);
}

// Promote even multiples of 128 bytes (multiples of 256 bytes) by +128 bytes
// so row-major buffers avoid 256-byte channel camping. Returns 0 on invalid
// arguments or uint32_t overflow.
HM_PACK uint32_t odd_stride_128b(uint32_t cols, uint32_t elem_bytes) {
    if (!cols || !elem_bytes || elem_bytes > 128 || (elem_bytes & (elem_bytes - 1)))
        return 0;
    uint64_t row_bytes = uint64_t(cols) * elem_bytes;
    if ((row_bytes & 255u) != 0) return cols;
    uint32_t pad = 128u / elem_bytes;
    if (cols > UINT32_MAX - pad) return 0;
    return cols + pad;
}

template <class T> HM_PACK T patch(T value, unsigned bit, hm_exceptions e, const T *values) {
    if (!(e.mask & bit)) return value;
    size_t pos = size_t(e.base) + __builtin_popcount(e.mask & (bit - 1));
    return values[pos];
}
HM_PACK uint8_t unpack_scale2(hm_scales2 s, size_t i, unsigned word) {
    unsigned code = word >> (2 * (i % 16)) & 3;
    uint8_t raw = s.lut >> (code * 8);
    return s.pages
               ? patch(raw, 1u << (i % 32), s.exceptions[s.pages[i / 1024] + i / 32 % 32], s.values)
               : raw;
}
HM_PACK uint8_t scale2(hm_scales2 s, size_t i) {
    return unpack_scale2(s, i, s.codes[i / 16]);
}

HM_PACK bool valid_u2(hm_weights_u2 w) {
    auto s = w.scales;
    return w.data && !(reinterpret_cast<uintptr_t>(w.data) & 15) &&
           s.codes && !(reinterpret_cast<uintptr_t>(s.codes) & 3) &&
           bool(s.pages) == bool(s.exceptions) && bool(s.pages) == bool(s.values) &&
           !(reinterpret_cast<uintptr_t>(s.pages) & 3) &&
           !(reinterpret_cast<uintptr_t>(s.exceptions) & 3);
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

// Keep both operands of an 8x8 tile group together in the last-level
// cache. Interleave row/column bits for full squares. A clipped edge
// visits only the live rows and columns, with no padded work IDs.
HM_PACK TilePosition persistent_tile(unsigned id, unsigned nx, unsigned ny) {
    unsigned top = id / (8 * nx) * 8;
    unsigned height = ny - top < 8 ? ny - top : 8;
    unsigned band = id - top * nx;
    unsigned left = band / (8 * height) * 8;
    unsigned i = band - left * height;
    if (height < 8 || nx - left < 8) return {top + i % height, left + i / height};
    unsigned row = (i & 1) | ((i >> 1) & 2) | ((i >> 2) & 4);
    unsigned col = ((i >> 1) & 1) | ((i >> 2) & 2) | ((i >> 3) & 4);
    return {top + row, left + col};
}

inline unsigned persistent_cols(unsigned m, unsigned n, unsigned k, unsigned wgps) {
    if (m < 128 || k < 2048) return 0;
    uint64_t ny = (m + 127) / 128;
    if (ny * ((n + 63) / 64) > UINT32_MAX) return 0;
    return ny * ((n + 127) / 128) >= 4 * wgps ? 128 : 64;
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
