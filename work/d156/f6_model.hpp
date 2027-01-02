#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace d156 {

constexpr int K = 5120;
constexpr int N = 129280;
constexpr int PERIOD = 80;
constexpr int LOCAL_ROWS[3] = {43104, 43104, 43072};
constexpr int LOCAL_OFF[3] = {0, 43104, 86208};
constexpr uint32_t kPickError = N;

using Row = std::array<float, K>;

inline uint32_t bits(float x) {
    return std::bit_cast<uint32_t>(x);
}
inline float from_bits(uint32_t u) {
    return std::bit_cast<float>(u);
}
inline float bf16_to_f32(uint16_t h) {
    return from_bits(uint32_t(h) << 16);
}
inline uint16_t f32_to_bf16_bits(float x) { return uint16_t(bits(x) >> 16); }

struct Rng {
    uint64_t s;
    uint64_t next() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return s;
    }
};

inline float random_eligible_bf16(Rng &rng) {
    uint64_t u = rng.next();
    if ((u & 255u) == 0u) return (u & 256u) ? -0.0f : 0.0f;
    unsigned sign = unsigned(u >> 8) & 1u;
    unsigned mant = unsigned(u >> 9) & 127u;
    unsigned exp = 95u + unsigned(u >> 16) % 64u; // 2^-32 .. below 2^32
    return from_bits((sign << 31) | (exp << 23) | (mant << 16));
}

inline bool bf16_encoded(float x) { return (bits(x) & 65535u) == 0u; }

// Same logical summary domain as the a134 executable source, written independently.
struct Summary {
    float pivot;
    float tail;
};

struct Interval {
    float lo;
    float hi;
};

inline Summary summarize(const Row &v, bool weight, bool *non_bf16 = nullptr) {
    float tail = 0.f;
    for (int j = 0; j < K; ++j) {
        if (!bf16_encoded(v[j])) {
            if (non_bf16) *non_bf16 = true;
            return {0.f, -1.f};
        }
        const float a = std::fabs(v[j]);
        if (a != 0.f && !(a >= 0x1p-32f && a <= 0x1p32f)) return {0.f, -1.f};
        if (j) tail = weight ? (tail + a) : std::max(tail, a);
    }
    return {v[0], tail};
}

inline Interval bound_interval(Summary x, Summary w) {
    if (x.tail < 0.f || w.tail < 0.f) return {-INFINITY, INFINITY};
    const float p = x.pivot * w.pivot;
    if (!x.tail || !w.tail) return {p, p};
    constexpr float d = 0x1p-10f;
    const float a = (w.tail * x.tail) * (1.f + d);
    return {std::fma(-d, std::fabs(p), p) - a,
            std::fma(d, std::fabs(p), p) + a};
}

inline bool may_skip(Interval possible, int col, Interval witness, int id) {
    return possible.hi < witness.lo ||
           (possible.hi == witness.lo && col > id);
}

// Independent value-level model of the F6 packed/raw lane traversal.
// lane l processes groups (l + 32*s + shift) mod (K/8), j=0..7, with shift=(col*8)%groups.
inline float f6_lane_model(const Row &x, const Row &w, int col) {
    constexpr unsigned groups = K / 8;
    const unsigned shift = (unsigned(col) * 8u) % groups;
    float sums[32][4]{};
    for (unsigned lane = 0; lane < 32; ++lane) {
        for (unsigned step = lane; step < groups; step += 32) {
            unsigned g = step + shift;
            if (g >= groups) g -= groups;
            const unsigned base = g * 8;
            for (unsigned j = 0; j < 8; ++j)
                sums[lane][j % 4] = std::fma(w[base + j], x[base + j], sums[lane][j % 4]);
        }
    }
    float lane[32];
    for (unsigned l = 0; l < 32; ++l)
        lane[l] = (sums[l][0] + sums[l][1]) + (sums[l][2] + sums[l][3]);
    for (int m = 16; m; m /= 2)
        for (int i = 0; i < m; ++i) lane[i] = lane[i] + lane[i + m];
    return lane[0];
}

// Independently reproduced order used by a134 score(), retained as a cross-check.
inline float reference_order_score(const Row &x, const Row &w, int local) {
    float sums[32][4]{};
    for (int t = 0; t < K / 8; ++t) {
        const int base = 8 * ((t + local * 8) % (K / 8));
        for (int j = 0; j < 8; ++j) {
            auto &acc = sums[t % 32][j % 4];
            acc = std::fma(w[base + j], x[base + j], acc);
        }
    }
    float lane[32];
    for (int i = 0; i < 32; ++i) {
        auto &s = sums[i];
        lane[i] = (s[0] + s[1]) + (s[2] + s[3]);
    }
    for (int m = 16; m; m /= 2)
        for (int i = 0; i < m; ++i) lane[i] += lane[i + m];
    return lane[0];
}

inline uint64_t shortlist_key(float v, unsigned id) {
    const unsigned u = v == 0.f ? 0u : bits(v);
    const unsigned ordered = (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
    return (uint64_t(ordered) << 16) | (65535u - id);
}

inline void decode_shortlist_key(uint64_t key, uint32_t col_off, uint32_t &token, float &val) {
    if (key == 0ull) {
        token = UINT32_MAX;
        val = -INFINITY;
        return;
    }
    const uint32_t local_id = 65535u - uint32_t(key & 0xffffu);
    const uint32_t ordered = uint32_t(key >> 16);
    const uint32_t raw = (ordered & 0x80000000u) ? (ordered ^ 0x80000000u) : ~ordered;
    val = from_bits(raw);
    token = col_off + local_id;
}

// Own implementation of the HMZ3 block codec used by V's packed head path.
// This is test code, not V code: it verifies that decoded logical BF16 values
// feeding the lane traversal are bit-identical to raw BF16 rows.
struct ZipEncodedRow {
    std::vector<uint8_t> sm;
    std::vector<uint32_t> planes;
    std::vector<uint32_t> prefix;
    std::vector<uint8_t> escape;
};

inline ZipEncodedRow zip3_encode_row(const Row &row) {
    ZipEncodedRow z;
    z.sm.resize(K);
    z.planes.assign(3 * K / 32, 0u);
    z.prefix.resize(K / 32);
    for (int i = 0; i < K; ++i) {
        if (!bf16_encoded(row[i])) {
            std::abort();
        }
        const unsigned h = f32_to_bf16_bits(row[i]);
        const unsigned e = (h >> 7) & 255u;
        const unsigned code = (e >= 120u && e <= 126u) ? (e - 120u) : 7u;
        if (!(i % 32)) z.prefix[i / 32] = unsigned(z.escape.size());
        if (code == 7u) z.escape.push_back(uint8_t(e));
        z.sm[i] = uint8_t((h & 127u) | ((h >> 8) & 128u));
        for (unsigned q = 0; q < 3; ++q)
            z.planes[3 * (i / 32) + q] |= unsigned((code >> q) & 1u) << (i % 32);
    }
    z.escape.push_back(0);
    return z;
}

inline unsigned zip_perm(unsigned hi, unsigned lo, unsigned mask) {
    unsigned out = 0;
    for (int j = 0; j < 32; j += 8) {
        const unsigned i = (mask >> j) & 255u;
        if (i < 8u) out |= (((i < 4u ? lo : hi) >> (8 * (i % 4u))) & 255u) << j;
    }
    return out;
}

inline std::array<uint32_t, 4> zip_unzip8_core(unsigned a, unsigned b, unsigned c,
                                               unsigned offset, uint64_t sm,
                                               uint64_t escapes) {
    unsigned out[4]{};
    const unsigned mask = a & b & c;
    const unsigned hits = (mask >> offset) & 255u;
    unsigned e[2], bitsv[2];
    const auto spread = [](unsigned plane, unsigned shift) {
        return (((plane >> shift) & 15u) * 0x00204081u) & 0x01010101u;
    };
    for (unsigned h = 0; h < 2; ++h) {
        const unsigned shift = offset + 4u * h;
        const unsigned codes = (spread(a & ~mask, shift)) |
                               (spread(b, shift) << 1) |
                               (spread(c, shift) << 2);
        e[h] = 120u * 0x01010101u + codes;
        bitsv[h] = spread(mask, shift);
    }
    for (unsigned h = 0; h < 2; ++h) {
        const unsigned select = bitsv[h] * 255u;
        const unsigned rank = bitsv[h] * 0x01010100u;
        const unsigned pick = (0x03020100u & ~select) |
                              ((0x04040404u + rank) & select);
        const unsigned skip = h ? unsigned(__builtin_popcount(hits & 15u)) : 0u;
        const unsigned v = zip_perm(unsigned(escapes >> (skip * 8u)), e[h], pick);
        const unsigned s = unsigned(sm >> (32u * h));
        const unsigned lo = (s & 0x7f7f7f7fu) | ((v << 7) & 0x80808080u);
        const unsigned hi = (s & 0x80808080u) | ((v >> 1) & 0x7f7f7f7fu);
        out[2 * h] = zip_perm(hi, lo, 0x05010400u);
        out[2 * h + 1] = zip_perm(hi, lo, 0x07030602u);
    }
    return {out[0], out[1], out[2], out[3]};
}

inline Row zip3_decode_row(const ZipEncodedRow &z) {
    Row out{};
    constexpr int blocks = K / 32;
    for (int blk = 0; blk < blocks; ++blk) {
        const unsigned a = z.planes[3 * blk + 0];
        const unsigned b = z.planes[3 * blk + 1];
        const unsigned c = z.planes[3 * blk + 2];
        const unsigned mask = a & b & c;
        for (unsigned q = 0; q < 4; ++q) {
            const unsigned offset = q * 8u;
            const unsigned hits = (mask >> offset) & 255u;
            const unsigned before = mask & ((1u << offset) - 1u);
            const unsigned start = z.prefix[blk] + unsigned(__builtin_popcount(before));
            const unsigned count = unsigned(__builtin_popcount(hits));
            if (size_t(start) + count > z.escape.size()) std::abort();
            uint64_t escapes = 0;
            for (unsigned t = 0; t < count; ++t)
                escapes |= uint64_t(z.escape[start + t]) << (8u * t);
            uint64_t sm = 0;
            for (unsigned j = 0; j < 8; ++j)
                sm |= uint64_t(z.sm[blk * 32 + int(offset) + int(j)]) << (8u * j);
            const auto words = zip_unzip8_core(a, b, c, offset, sm, escapes);
            for (unsigned j = 0; j < 8; ++j) {
                const unsigned word = words[j / 2];
                const uint16_t h = uint16_t((word >> (16 * (j % 2))) & 65535u);
                out[blk * 32 + int(offset) + int(j)] = bf16_to_f32(h);
            }
        }
    }
    return out;
}

} // namespace d156
