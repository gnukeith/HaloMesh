#pragma once
#ifdef __HIPCC__
#include <hip/hip_runtime.h>
#endif
#include "halomesh_zip3v2.h"
#include "packed.hpp"
#include "wave.hpp"
#include <stdint.h>
#ifndef __HIP_DEVICE_COMPILE__
#include <cstring>
#include <vector>
#endif

// HMZ3-v2 (version 3, 256-weight superblock prefix) zero-LUT CPU and gfx1151 codec.
//
// Format version 3 replaces the per-32-block uint32_t prefix array (1.000 bpw)
// with one cumulative-escape prefix per 256-weight superblock (0.125 bpw,
// saving 0.875 bpw = 28 bytes per 256 weights).
//
// Design invariants:
//   * Zero lookup tables on both host and device.
//   * Zero quarter-rate 32-bit integer multiplies and zero 64-bit shifts inside
//     the decode path (spread uses 2-stage bit-scatter; select uses v_perm_b32;
//     rank uses byte-lane prefix add; escape extraction uses 32-bit v_perm_b32).
//   * Strict fail-closed validation on version, magic, header padding, length,
//     sentinel, canonical super_prefix values, and zero tail bitplane padding.
#ifdef __HIPCC__
#define HM_ZIP3V2_PACK __host__ __device__ __forceinline__
#else
#define HM_ZIP3V2_PACK inline
#endif

namespace hm {

using ::hm_zip3_v2;

inline constexpr uint32_t kZip3V2Version = 3u;
inline constexpr size_t kZip3V2HeaderBytes = 40u;

struct Zip3V2Header {
    uint64_t n;
    uint64_t blocks;
    uint64_t supers;
    uint64_t escapes;
    uint8_t first;
};

HM_ZIP3V2_PACK uint64_t zip3v2_blocks(uint64_t n) { return (n + 31ull) >> 5; }
HM_ZIP3V2_PACK uint64_t zip3v2_supers(uint64_t blocks) { return (blocks + 7ull) >> 3; }

HM_ZIP3V2_PACK uint64_t zip3v2_exact_size(uint64_t n, uint64_t escapes) {
    const uint64_t blocks = zip3v2_blocks(n);
    const uint64_t supers = zip3v2_supers(blocks);
    return uint64_t(kZip3V2HeaderBytes) + n + blocks * 12ull + supers * 4ull + escapes + 1ull;
}

// Multiply-free, LUT-free 4-bit nibble scatter:
// extracts bits [shift .. shift+3] into byte lanes 0, 8, 16, 24.
// Uses isolated bit pairs + v_perm_b32 so LLVM emits zero v_mul_u32_u24 / v_mul_lo_u32.
HM_ZIP3V2_PACK uint32_t zip3v2_spread4(uint32_t plane, uint32_t shift) {
    const uint32_t y = plane >> shift;
    const uint32_t p02 = (y & 1u) | (((y >> 2) & 1u) << 8);
    const uint32_t p13 = ((y >> 1) & 1u) | (((y >> 3) & 1u) << 8);
    return perm(p13, p02, 0x05010400u);
}

// Multiply-free byte broadcast of low byte v into all four bytes of a u32.
HM_ZIP3V2_PACK uint32_t zip3v2_bcast_u8(uint32_t v) {
    return perm(0u, v, 0x00000000u);
}

// Multiply-free exclusive byte-lane prefix sum + 0x04040404u selector offset.
// Uses v_perm_b32 lane shifts so LLVM never folds into v_mad_u64_u32 / v_mul_lo_u32.
HM_ZIP3V2_PACK uint32_t zip3v2_pick_escape_lanes(uint32_t bits) {
    const uint32_t s1 = perm(0u, bits, 0x0201000cu);
    const uint32_t s2 = perm(0u, bits, 0x01000c0cu);
    const uint32_t s3 = perm(0u, bits, 0x000c0c0cu);
    return (0x04040404u + s1) + (s2 + s3);
}

// Read `count` (1..8) escape bytes starting at `start` into (w0, w1) with byte 0
// at byte index `shift` (0..7) of the 8-byte window {w1, w0}. Uses only 32-bit
// offsets and 32-bit shifts so AMDGPU emits zero v_lshrrev_b64 / v_mad_u64_u32.
HM_ZIP3V2_PACK void zip3v2_escape_words(const uint8_t *data, uint32_t start, uint32_t count,
                                        uint32_t &w0, uint32_t &w1, uint32_t &shift) {
    const uint32_t end = start + count;
    if (end >= 8u) {
        const uint8_t *src = data + (end - 8u);
        __builtin_memcpy(&w0, src, 4);
        __builtin_memcpy(&w1, src + 4, 4);
        shift = 8u - count;
        return;
    }
    w0 = 0u;
    w1 = 0u;
    shift = 0u;
    uint32_t pos = start;
    uint32_t k = 0u;
    if (count >= 4u) {
        __builtin_memcpy(&w0, data + pos, 4);
        pos += 4u;
        k = 4u;
    }
    for (; k < count; ++k) {
        const uint32_t b = uint32_t(data[pos++]);
        if (k < 4u)
            w0 |= b << (k << 3);
        else
            w1 |= b << ((k - 4u) << 3);
    }
}

// Multiply-free, 64-bit-shift-free 8-weight BF16 decode from a resolved ZipBlock.
// Bit-for-bit identical to hm::unzip8(hm_zip3, ...) for all inputs.
HM_ZIP3V2_PACK ZipStrip unzip8_u32(const uint8_t *exponents, uint8_t first, ZipBlock p,
                                   uint32_t offset_in_block, uint32_t sm_lo, uint32_t sm_hi) {
    uint32_t out[4];
    const uint32_t mask = p.a & p.b & p.c;
    const uint32_t hits = (mask >> offset_in_block) & 255u;
    uint32_t ew0 = 0u, ew1 = 0u, eshift = 0u;
    if (hits) {
        const uint32_t before = uint32_t(__builtin_popcount(mask & ((1u << offset_in_block) - 1u)));
        const uint32_t start = p.base + before;
        const uint32_t count = uint32_t(__builtin_popcount(hits));
        zip3v2_escape_words(exponents, start, count, ew0, ew1, eshift);
    }
    uint32_t first4 = uint32_t(first) | (uint32_t(first) << 8);
    first4 |= first4 << 16;
    const uint32_t a_nomask = p.a & ~mask;
#ifdef __HIPCC__
#pragma unroll
#endif
    for (uint32_t h = 0; h < 2; ++h) {
        const uint32_t shift = offset_in_block + (h << 2);
        const uint32_t codes = zip3v2_spread4(a_nomask, shift) |
                               (zip3v2_spread4(p.b, shift) << 1) |
                               (zip3v2_spread4(p.c, shift) << 2);
        uint32_t e = first4 + codes;
        if (hits) {
            const uint32_t bits = zip3v2_spread4(mask, shift);
            const uint32_t select = perm(0u, 0x0000ff00u, bits);
            const uint32_t pick_esc = zip3v2_pick_escape_lanes(bits);
            const uint32_t pick = (0x03020100u & ~select) | (pick_esc & select);
            const uint32_t skip = h ? uint32_t(__builtin_popcount(hits & 15u)) : 0u;
            const uint32_t esc_sel = 0x03020100u + zip3v2_bcast_u8(eshift + skip);
            const uint32_t esc_word = perm(ew1, ew0, esc_sel);
            e = perm(esc_word, e, pick);
        }
        const uint32_t sm = h ? sm_hi : sm_lo;
        const uint32_t lo = (sm & 0x7f7f7f7fu) | ((e << 7) & 0x80808080u);
        const uint32_t hi = (sm & 0x80808080u) | ((e >> 1) & 0x7f7f7f7fu);
        out[2 * h] = perm(hi, lo, 0x05010400u);
        out[2 * h + 1] = perm(hi, lo, 0x07030602u);
    }
    return __builtin_bit_cast(ZipStrip, out);
}

// Random-access block base derivation: 1 super_prefix load + at most 7 popcounts.
HM_ZIP3V2_PACK uint32_t zip3v2_block_base_u32(hm_zip3_v2 w, uint32_t block) {
    const uint32_t super = block >> 3;
    const uint32_t rem = block & 7u;
    const uint32_t start = super << 3;
    uint32_t base = w.super_prefix[super];
    const uint32_t *p = w.planes + (start << 1) + start;
#ifdef __HIPCC__
#pragma unroll 7
#endif
    for (uint32_t b = 0; b < rem; ++b) {
        base += uint32_t(__builtin_popcount(p[0] & p[1] & p[2]));
        p += 3;
    }
    return base;
}

HM_ZIP3V2_PACK unsigned zip3v2_block_base(hm_zip3_v2 w, size_t block) {
    const size_t super = block >> 3;
    const size_t start = super << 3;
    const uint32_t rem = uint32_t(block - start);
    unsigned base = w.super_prefix[super];
    const uint32_t *p = w.planes + (start << 1) + start;
#ifdef __HIPCC__
#pragma unroll 7
#endif
    for (uint32_t b = 0; b < rem; ++b) {
        base += uint32_t(__builtin_popcount(p[0] & p[1] & p[2]));
        p += 3;
    }
    return base;
}

HM_ZIP3V2_PACK ZipBlock zip_block(hm_zip3_v2 w, size_t block) {
    const uint32_t *p = w.planes + (block << 1) + block;
    return {p[0], p[1], p[2], zip3v2_block_base(w, block)};
}

HM_ZIP3V2_PACK ZipBlock zip_block_u32(hm_zip3_v2 w, uint32_t block) {
    const uint32_t *p = w.planes + (block << 1) + block;
    return {p[0], p[1], p[2], zip3v2_block_base_u32(w, block)};
}

#ifdef __HIPCC__
// Wave32 cooperative superblock base scan:
// Assumes lane l (0..31) owns quad q = l >> 2 (block 8*super + q) and already
// holds its block's escape count `block_escapes` (uniform across the 4 lanes of quad q).
// Computes `super_base + sum_{j < q} block_escapes[j]` in 3 wave shuffles with
// zero redundant global plane loads and zero lookup tables.
__device__ __forceinline__ uint32_t zip3v2_wave_block_base(uint32_t super_base,
                                                           uint32_t block_escapes,
                                                           uint32_t lane) {
    uint32_t total = block_escapes;
    uint32_t incl = block_escapes;
    {
        uint32_t adj = exchange<4>(total);
        if (lane & 4u) incl += adj;
        total += adj;
    }
    {
        uint32_t adj = exchange<8>(total);
        if (lane & 8u) incl += adj;
        total += adj;
    }
    {
        uint32_t adj = exchange<16>(total);
        if (lane & 16u) incl += adj;
    }
    return super_base + (incl - block_escapes);
}
#endif

HM_ZIP3V2_PACK ZipStrip unzip8(hm_zip3_v2 w, ZipBlock p, size_t i, uint64_t sign_mantissa) {
    const uint32_t sm_lo = uint32_t(sign_mantissa);
    const uint32_t sm_hi = uint32_t(sign_mantissa >> 32);
    return unzip8_u32(w.exponents, w.first, p, uint32_t(i & 31u), sm_lo, sm_hi);
}

HM_ZIP3V2_PACK ZipStrip unzip8(hm_zip3_v2 w, ZipBlock p, size_t i) {
    uint32_t sm_lo, sm_hi;
    __builtin_memcpy(&sm_lo, w.sign_mantissa + i, 4);
    __builtin_memcpy(&sm_hi, w.sign_mantissa + i + 4, 4);
    return unzip8_u32(w.exponents, w.first, p, uint32_t(i & 31u), sm_lo, sm_hi);
}

HM_ZIP3V2_PACK hm_bf16 unzip(hm_zip3_v2 w, size_t i) {
    const size_t strip_i = i & ~size_t(7);
    const ZipBlock zb = zip_block(w, i >> 5);
    uint32_t sm_lo, sm_hi;
    __builtin_memcpy(&sm_lo, w.sign_mantissa + strip_i, 4);
    __builtin_memcpy(&sm_hi, w.sign_mantissa + strip_i + 4, 4);
    return unzip8_u32(w.exponents, w.first, zb, uint32_t(strip_i & 31u), sm_lo, sm_hi)[i & 7u];
}

#ifndef __HIP_DEVICE_COMPILE__

inline bool zip3v2_validate_header(const uint8_t *src, size_t len, uint64_t logical_bytes,
                                   Zip3V2Header &hdr) {
    if (!src || len < kZip3V2HeaderBytes + 1u) return false;
    if (std::memcmp(src, "HMZ3", 4) != 0) return false;
    uint32_t version = 0;
    uint64_t n = 0, blocks = 0, escapes = 0;
    std::memcpy(&version, src + 4, 4);
    std::memcpy(&n, src + 8, 8);
    const uint8_t first = src[16];
    for (size_t i = 17; i < 24; ++i)
        if (src[i] != 0) return false;
    std::memcpy(&blocks, src + 24, 8);
    std::memcpy(&escapes, src + 32, 8);
    if (version != kZip3V2Version || n == 0 || first > 249u) return false;
    if (n > (UINT64_MAX - 1ull) / 2ull) return false;
    if (logical_bytes && logical_bytes != n * 2ull) return false;
    if (n > len - (kZip3V2HeaderBytes + 1u)) return false;
    const uint64_t want_blocks = zip3v2_blocks(n);
    const uint64_t want_supers = zip3v2_supers(want_blocks);
    if (blocks != want_blocks || escapes > n || escapes > UINT32_MAX) return false;
    // Overflow-safe exact byte-length verification.
    const uint64_t rem = uint64_t(len) - uint64_t(kZip3V2HeaderBytes + 1u) - n;
    if (blocks > rem / 12ull) return false;
    const uint64_t rem2 = rem - blocks * 12ull;
    if (want_supers > rem2 / 4ull) return false;
    if (escapes != rem2 - want_supers * 4ull) return false;
    if (src[len - 1u] != 0) return false;
    hdr = {n, blocks, want_supers, escapes, first};
    return true;
}

// Fail-closed validation of canonical super_prefix values, zero tail padding,
// and exact escape count. Optionally writes every derived per-block base.
inline bool zip3v2_validate_payload(const uint8_t *src, size_t len, const Zip3V2Header &hdr,
                                    uint32_t *block_bases_out = nullptr) {
    if (!src || len != zip3v2_exact_size(hdr.n, hdr.escapes)) return false;
    const uint8_t *planes = src + kZip3V2HeaderBytes + hdr.n;
    const uint8_t *super = planes + hdr.blocks * 12ull;
    if (hdr.n & 31ull) {
        const uint32_t tail_mask = (1u << uint32_t(hdr.n & 31ull)) - 1u;
        const uint8_t *last = planes + (hdr.blocks - 1ull) * 12ull;
        for (unsigned k = 0; k < 3u; ++k) {
            uint32_t w = 0;
            std::memcpy(&w, last + 4u * k, 4);
            if (w & ~tail_mask) return false;
        }
    }
    uint64_t running = 0;
    uint32_t prev_super = 0;
    for (uint64_t b = 0; b < hdr.blocks; ++b) {
        if ((b & 7ull) == 0) {
            uint32_t stored = 0;
            std::memcpy(&stored, super + (b >> 3) * 4ull, 4);
            if (stored != running) return false;
            if (b != 0 && stored < prev_super) return false;
            prev_super = stored;
        }
        if (block_bases_out) block_bases_out[b] = uint32_t(running);
        uint32_t w[3];
        std::memcpy(w, planes + b * 12ull, 12);
        running += uint32_t(__builtin_popcount(w[0] & w[1] & w[2]));
        if (running > hdr.escapes) return false;
    }
    return running == hdr.escapes;
}

// Strict device/host view constructor for GPU matrices (requires n % 32 == 0 and
// 4-byte aligned plane/super_prefix addresses in the device arena).
inline bool zip3v2_view(const uint8_t *host, const uint8_t *dev, size_t len, uint64_t logical,
                        hm_zip3_v2 &view) {
    view = {};
    if (!host || !dev) return false;
    Zip3V2Header hdr{};
    if (!zip3v2_validate_header(host, len, logical, hdr)) return false;
    if ((hdr.n & 31ull) != 0) return false;
    const uintptr_t planes_addr = uintptr_t(dev) + kZip3V2HeaderBytes + size_t(hdr.n);
    if (planes_addr & 3u) return false;
    if (!zip3v2_validate_payload(host, len, hdr)) return false;
    const uint8_t *dev_sm = dev + kZip3V2HeaderBytes;
    const uint8_t *dev_planes = dev_sm + hdr.n;
    const uint8_t *dev_super = dev_planes + hdr.blocks * 12ull;
    const uint8_t *dev_exp = dev_super + hdr.supers * 4ull;
    view = {dev_sm, reinterpret_cast<const uint32_t *>(dev_planes),
            reinterpret_cast<const uint32_t *>(dev_super), dev_exp, hdr.first};
    return true;
}

// Best 7-consecutive-exponent window [first .. first+6], first in [0..249].
inline uint8_t zip3v2_best_window(const uint16_t *words, size_t n) {
    uint64_t hist[256]{};
    for (size_t i = 0; i < n; ++i) ++hist[(words[i] >> 7) & 0xffu];
    uint64_t best = 0;
    uint8_t base = 0;
    for (unsigned b = 0; b <= 249u; ++b) {
        uint64_t sum = 0;
        for (unsigned k = 0; k < 7u; ++k) sum += hist[b + k];
        if (sum > best) {
            best = sum;
            base = uint8_t(b);
        }
    }
    return base;
}

// Lossless CPU encoder for HMZ3-v2 (version 3, 256-weight superblocks).
// Preserves all 65,536 BF16 bit patterns including +0/-0/subnormals/Inf/NaN payloads.
inline bool zip3v2_encode(const uint16_t *words, size_t n, std::vector<uint8_t> &out,
                          int force_first = -1) {
    out.clear();
    if (!words || n == 0 || n > (UINT64_MAX - 1ull) / 2ull) return false;
    if (force_first > 249 || force_first < -1) return false;
    const uint8_t first = force_first >= 0 ? uint8_t(force_first) : zip3v2_best_window(words, n);
    const uint64_t blocks = zip3v2_blocks(n);
    const uint64_t supers = zip3v2_supers(blocks);
    std::vector<uint8_t> sm(n);
    std::vector<uint32_t> planes(size_t(blocks) * 3u, 0u);
    std::vector<uint32_t> super_prefix(size_t(supers), 0u);
    std::vector<uint8_t> exponents;
    exponents.reserve(n / 8u + 16u);
    uint64_t running = 0;
    for (uint64_t b = 0; b < blocks; ++b) {
        if ((b & 7ull) == 0) {
            if (running > UINT32_MAX) return false;
            super_prefix[size_t(b >> 3)] = uint32_t(running);
        }
        uint32_t p0 = 0, p1 = 0, p2 = 0;
        const size_t base_i = size_t(b) * 32u;
        const unsigned lim = (base_i + 32u <= n) ? 32u : unsigned(n - base_i);
        for (unsigned lane = 0; lane < lim; ++lane) {
            const uint16_t u = words[base_i + lane];
            const unsigned exp = (u >> 7) & 0xffu;
            sm[base_i + lane] = uint8_t((((u >> 15) & 1u) << 7) | (u & 0x7fu));
            unsigned code;
            if (exp >= first && exp < unsigned(first) + 7u) {
                code = exp - first;
            } else {
                code = 7u;
                exponents.push_back(uint8_t(exp));
                ++running;
            }
            const uint32_t bit = 1u << lane;
            if (code & 1u) p0 |= bit;
            if (code & 2u) p1 |= bit;
            if (code & 4u) p2 |= bit;
        }
        planes[size_t(b) * 3u + 0u] = p0;
        planes[size_t(b) * 3u + 1u] = p1;
        planes[size_t(b) * 3u + 2u] = p2;
    }
    if (running != exponents.size() || running > UINT32_MAX) return false;
    const uint64_t total = zip3v2_exact_size(n, running);
    out.resize(size_t(total), 0u);
    std::memcpy(out.data(), "HMZ3", 4);
    std::memcpy(out.data() + 4, &kZip3V2Version, 4);
    const uint64_t n64 = uint64_t(n);
    std::memcpy(out.data() + 8, &n64, 8);
    out[16] = first;
    // bytes 17..23 stay zero.
    std::memcpy(out.data() + 24, &blocks, 8);
    std::memcpy(out.data() + 32, &running, 8);
    size_t pos = kZip3V2HeaderBytes;
    std::memcpy(out.data() + pos, sm.data(), n);
    pos += n;
    std::memcpy(out.data() + pos, planes.data(), size_t(blocks) * 12u);
    pos += size_t(blocks) * 12u;
    std::memcpy(out.data() + pos, super_prefix.data(), size_t(supers) * 4u);
    pos += size_t(supers) * 4u;
    if (!exponents.empty()) {
        std::memcpy(out.data() + pos, exponents.data(), exponents.size());
        pos += exponents.size();
    }
    out[pos] = 0u;
    return true;
}

// Strict fail-closed CPU decoder for HMZ3-v2 into BF16 bytes (little-endian uint16_t).
inline bool zip3v2_decode_bytes(const uint8_t *src, size_t len, uint64_t logical_bytes,
                                std::vector<uint8_t> &out) {
    out.clear();
    Zip3V2Header hdr{};
    if (!zip3v2_validate_header(src, len, logical_bytes, hdr)) return false;
    std::vector<uint32_t> bases(size_t(hdr.blocks));
    if (!zip3v2_validate_payload(src, len, hdr, bases.data())) return false;
    const uint8_t *sm = src + kZip3V2HeaderBytes;
    const uint8_t *planes = sm + hdr.n;
    const uint8_t *exps = planes + hdr.blocks * 12ull + hdr.supers * 4ull;
    out.resize(size_t(hdr.n) * 2u);
    for (uint64_t b = 0; b < hdr.blocks; ++b) {
        uint32_t pl[3];
        std::memcpy(pl, planes + b * 12ull, 12);
        const uint32_t mask = pl[0] & pl[1] & pl[2];
        const uint64_t base_i = b * 32ull;
        const uint32_t lim = (base_i + 32ull <= hdr.n) ? 32u : uint32_t(hdr.n - base_i);
        uint32_t epos = bases[size_t(b)];
        // Fast strip path for aligned full 8-weight strips using the exact zero-LUT decoder.
        uint32_t lane = 0;
        if (lim == 32u) {
            const ZipBlock zb{pl[0], pl[1], pl[2], epos};
            for (; lane < 32u; lane += 8u) {
                uint32_t sm_lo, sm_hi;
                std::memcpy(&sm_lo, sm + base_i + lane, 4);
                std::memcpy(&sm_hi, sm + base_i + lane + 4, 4);
                const ZipStrip s = unzip8_u32(exps, hdr.first, zb, lane, sm_lo, sm_hi);
                std::memcpy(out.data() + (base_i + lane) * 2ull, &s, sizeof(s));
            }
            continue;
        }
        for (; lane < lim; ++lane) {
            const uint32_t code = ((pl[0] >> lane) & 1u) | (((pl[1] >> lane) & 1u) << 1) |
                                  (((pl[2] >> lane) & 1u) << 2);
            uint32_t exponent = (uint32_t(hdr.first) + code) & 0xffu;
            if ((mask >> lane) & 1u) {
                if (epos >= hdr.escapes) return false;
                exponent = exps[epos++];
            }
            const uint8_t s = sm[base_i + lane];
            const uint16_t word = uint16_t((s & 0x7fu) | (exponent << 7) | ((s & 0x80u) << 8));
            out[(base_i + lane) * 2ull] = uint8_t(word);
            out[(base_i + lane) * 2ull + 1ull] = uint8_t(word >> 8);
        }
    }
    return true;
}

inline bool zip3v2_decode_words(const uint8_t *src, size_t len, std::vector<uint16_t> &words) {
    words.clear();
    std::vector<uint8_t> bytes;
    if (!zip3v2_decode_bytes(src, len, 0, bytes)) return false;
    words.resize(bytes.size() / 2u);
    std::memcpy(words.data(), bytes.data(), bytes.size());
    return true;
}

// CPU consumer: exact 4-chain + wave-reduction reference GEMV/GEMM matching
// dense_rows (K % 32 == 0) bit-for-bit without materializing the BF16 matrix.
inline bool zip3v2_cpu_gemv_ref(const hm_bf16 *x, hm_zip3_v2 w, float *y, uint32_t m, uint32_t n,
                                uint32_t k) {
    if (!x || !y || !w.sign_mantissa || !w.planes || !w.super_prefix || !w.exponents ||
        w.first > 249u || !m || !n || !k || (k & 31u))
        return false;
    for (uint32_t row = 0; row < n; ++row) {
        const size_t row_off = size_t(row) * k;
        for (uint32_t r = 0; r < m; ++r) {
            float lane_sum[32]{};
            for (uint32_t lane = 0; lane < 32u; ++lane) {
                float acc[4]{};
                for (uint32_t group = lane; group < k / 8u; group += 32u) {
                    const size_t i = row_off + size_t(group) * 8u;
                    const ZipStrip v = unzip8(w, zip_block(w, i >> 5), i);
                    ZipStrip a;
                    std::memcpy(&a, x + size_t(r) * k + size_t(group) * 8u, sizeof(a));
                    dense_accumulate(acc, v, a);
                }
                lane_sum[lane] = dense_sum(acc);
            }
            // Exact descending XOR wave reduction matching hm::sum_wave<32>.
            for (unsigned mask = 16u; mask >= 1u; mask >>= 1) {
                float next[32];
                for (unsigned l = 0; l < 32u; ++l) next[l] = lane_sum[l] + lane_sum[l ^ mask];
                for (unsigned l = 0; l < 32u; ++l) lane_sum[l] = next[l];
            }
            y[size_t(r) * n + row] = lane_sum[0];
        }
    }
    return true;
}

// Strict lossless read-only-disk in-memory conversion from HMZ3 v2 (per-block
// prefix) to HMZ3-v2 v3 (256-weight superblock prefix) inside a private RAM
// arena buffer. Validates the entire v2 header, prefix monotonicity, exact
// per-block escape counts, alignment, and sentinel BEFORE mutating RAM; zeroes
// the freed tail bytes; and re-validates the resulting v3 container via
// zip3v2_view. Never touches disk and never falls back silently.
inline bool zip3v2_transcode_v2_to_v3_inplace(uint8_t *host, const uint8_t *dev, size_t len,
                                              uint64_t logical, hm_zip3_v2 &view,
                                              size_t *new_len_out = nullptr) {
    view = {};
    if (new_len_out) *new_len_out = 0;
    if (!host || !dev || len < kZip3V2HeaderBytes + 1u || std::memcmp(host, "HMZ3", 4) != 0)
        return false;
    uint32_t version = 0;
    uint64_t n = 0, blocks = 0, escapes = 0;
    std::memcpy(&version, host + 4, 4);
    std::memcpy(&n, host + 8, 8);
    const uint8_t first = host[16];
    std::memcpy(&blocks, host + 24, 8);
    std::memcpy(&escapes, host + 32, 8);
    if (version != 2u || n == 0 || (n & 31ull) != 0 || first > 249u || logical != n * 2ull)
        return false;
    if (n > len - (kZip3V2HeaderBytes + 1u)) return false;
    if (blocks != n / 32ull || blocks > (len - (kZip3V2HeaderBytes + 1u) - n) / 16ull)
        return false;
    if (escapes > UINT32_MAX ||
        escapes != len - (kZip3V2HeaderBytes + 1u) - n - blocks * 16ull ||
        host[len - 1u] != 0u)
        return false;
    if ((uintptr_t(dev) + kZip3V2HeaderBytes + size_t(n)) & 3u) return false;

    const uint8_t *planes = host + kZip3V2HeaderBytes + n;
    uint8_t *prefix = host + kZip3V2HeaderBytes + n + blocks * 12ull;
    uint64_t running = 0;
    for (uint64_t b = 0; b < blocks; ++b) {
        uint32_t w[3]{}, start = 0;
        std::memcpy(w, planes + b * 12ull, 12);
        std::memcpy(&start, prefix + b * 4ull, 4);
        if (start != running) return false;
        running += uint32_t(__builtin_popcount(w[0] & w[1] & w[2]));
        if (running > escapes) return false;
    }
    if (running != escapes) return false;

    const uint64_t supers = zip3v2_supers(blocks);
    const uint64_t new_len = zip3v2_exact_size(n, escapes);
    if (new_len > len) return false;

    // Compact prefix[blocks] -> super_prefix[supers] in ascending order (s <= 8 * s).
    for (uint64_t s = 0; s < supers; ++s) {
        uint32_t sp = 0;
        std::memcpy(&sp, prefix + (s * 8ull) * 4ull, 4);
        std::memcpy(prefix + s * 4ull, &sp, 4);
    }
    uint8_t *old_exp = prefix + blocks * 4ull;
    uint8_t *new_exp = prefix + supers * 4ull;
    if (new_exp != old_exp) std::memmove(new_exp, old_exp, size_t(escapes) + 1u);
    if (new_len < len) std::memset(host + new_len, 0, size_t(len - new_len));

    std::memcpy(host + 4, &kZip3V2Version, 4);
    std::memset(host + 17, 0, 7);

    if (!zip3v2_view(host, dev, size_t(new_len), logical, view)) return false;
    if (new_len_out) *new_len_out = size_t(new_len);
    return true;
}

#endif // !__HIP_DEVICE_COMPILE__

#undef HM_ZIP3V2_PACK
} // namespace hm
