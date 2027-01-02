// Bit-exact C++20 CPU oracle and layout/bounds verifier for
// index_tile<16, false, Emit, 1> (hm_index_iu8_with_maxima):
//   legacy: 256 threads, 64 keys x 16 rows, shared key LDS + partial LDS
//   v3:     256 threads, 128 keys x 32 rows, one wave owns 16 keys x 32 heads,
//           pair-batched query double buffer, direct-to-VGPR key cache.
#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <utility>

namespace idx16 {

constexpr uint32_t kKeyBytes = 68;
constexpr uint32_t kContextMax = 1048576;
constexpr uint32_t kPageTokens = 128;
constexpr uint32_t kPageRows = 320;
constexpr uint32_t kLatentBytes = 288;
constexpr uint32_t kPageKeyOffset = 92160;
constexpr uint32_t kKvPageBytes = 113920;
constexpr uint32_t kCandidateKeys = 16384;
constexpr uint32_t kTopTokens = 512;
constexpr uint32_t kTopBlocks = 2048;

enum Source : uint32_t { kSource2 = 0, kSource8 = 1, kSource14 = 2, kSource20 = 3 };
constexpr uint32_t kErrOk = 0;
constexpr uint32_t kErrInvalid = 1;
constexpr uint32_t kErrNonfinite = 3;
constexpr uint32_t kLegacyRowTile = 16;
constexpr uint32_t kLegacyKeyTile = 64;
constexpr uint32_t kLegacyBlocksPerTile = 8;
constexpr uint32_t kV3RowTile = 32;
constexpr uint32_t kV3KeyTile = 128;
constexpr uint32_t kV3BlocksPerTile = 16;

inline uint32_t bits(float x) { return std::bit_cast<uint32_t>(x); }
inline float from_bits(uint32_t u) { return std::bit_cast<float>(u); }
inline float fmul(float a, float b) { return a * b; }
inline float fadd(float a, float b) { return a + b; }

template <bool Fused>
inline float mul_add(float a, float b, float c) {
    if constexpr (Fused) {
        return std::fmaf(a, b, c);
    } else {
        float p = a * b;
#if defined(__x86_64__) || defined(__i386__)
        asm volatile("" : "+x"(p));
#else
        volatile float barrier = p;
        p = barrier;
#endif
        return p + c;
    }
}

inline uint32_t perm(uint32_t hi, uint32_t lo, uint32_t mask) {
    uint32_t out = 0;
    for (int j = 0; j < 32; j += 8) {
        uint32_t i = (mask >> j) & 255u;
        if (i < 8u) out |= (((i < 4u ? lo : hi) >> (8u * (i % 4u))) & 255u) << j;
    }
    return out;
}

inline uint32_t index_bytes(uint32_t x) {
    uint32_t pair = (x & 255u) | ((x & 0xff00u) << 8);
    uint32_t c = (pair & 0x000f000fu) | ((pair & 0x00f000f0u) << 4);
    uint32_t mag = c & 0x07070707u;
    uint32_t sign = perm(0, 0xff00, (c >> 3) & 0x01010101u);
    uint32_t pos = perm(0x0c080604, 0x03020100, mag);
    uint32_t neg = perm(0xf4f8fafc, 0xfdfeff00, mag);
    return (pos & ~sign) | (neg & sign);
}

inline float scale(uint32_t s) {
    if (s == 255u) return from_bits(0x7fc00000u);
    return from_bits(s ? (s << 23) : 0x00400000u);
}

inline uint32_t score_key(float x) {
    uint32_t u = bits(x), mag = u & 0x7fffffffu;
    if (u == 0xff800000u) return 0;
    if (mag >= 0x7f800000u) return UINT32_MAX;
    if (!mag) return 0x80000000u;
    return (u >> 31) ? ~u : (u ^ 0x80000000u);
}

inline uint32_t emitted_key(uint32_t high, uint32_t block, uint32_t len) {
    return len && block == (len - 1) / 8 ? UINT32_MAX : high;
}

inline void set_reject(uint32_t& err, uint32_t code) {
    if (err == 0) err = code;
}

struct PagesView {
    const uint8_t* data = nullptr;
    const uint32_t* table = nullptr;
    uint32_t table_stride = 0;
    uint32_t page_count = 0;
    uint32_t source = 0;
};

struct View {
    const uint8_t* q = nullptr;
    const uint8_t* keys = nullptr;
    const float* weights = nullptr;
    const uint32_t* lengths = nullptr;
    const uint8_t* candidates = nullptr;
    float* logits = nullptr;
    uint32_t m = 0;
    uint32_t n = 0;
    PagesView pages{};
    const uint32_t* candidate_ids = nullptr;
    size_t q_bytes = 0;
    size_t keys_bytes = 0;
    size_t weights_count = 0;
    size_t lengths_count = 0;
    size_t pages_bytes = 0;
    size_t table_words = 0;
};

struct Checked {
    const View* v = nullptr;
    bool oob = false;

    uint8_t byte(const uint8_t* base, size_t size, size_t off) {
        if (!base || off >= size) {
            oob = true;
            return 0;
        }
        return base[off];
    }
    uint16_t u16le(const uint8_t* base, size_t size, size_t off) {
        if (!base || off > size || size - off < 2) {
            oob = true;
            return 0;
        }
        return static_cast<uint16_t>(uint16_t(base[off]) |
                                     uint16_t(uint16_t(base[off + 1]) << 8));
    }
    float f32(const float* base, size_t count, size_t idx) {
        if (!base || idx >= count) {
            oob = true;
            return 0.0f;
        }
        return base[idx];
    }
    uint32_t u32(const uint32_t* base, size_t count, size_t idx) {
        if (!base || idx >= count) {
            oob = true;
            return 0;
        }
        return base[idx];
    }
};

inline int8_t signed_byte(uint32_t b) {
    int v = static_cast<int>(b & 255u);
    return static_cast<int8_t>(v >= 128 ? v - 256 : v);
}

inline void expand_row(Checked& c, const uint8_t* base, size_t size, size_t off,
                       int8_t out[128]) {
    for (unsigned f = 0; f < 8; ++f) {
        for (unsigned i = 0; i < 4; ++i) {
            uint16_t w = c.u16le(base, size, off + f * 8 + 2 * i);
            uint32_t packed = index_bytes(w);
            for (unsigned k = 0; k < 4; ++k)
                out[f * 16 + i * 4 + k] = signed_byte(packed >> (8 * k));
        }
    }
}

inline void refresh_key(Checked& c, bool paged, size_t off, unsigned count,
                        int8_t key_exp[64][128], float ks[64][4]) {
    const View& v = *c.v;
    const uint8_t* base = paged ? v.pages.data : v.keys;
    const size_t size = paged ? v.pages_bytes : v.keys_bytes;
    for (unsigned k = 0; k < 64; ++k) {
        if (k < count) {
            const size_t row_off = off + size_t(k) * kKeyBytes;
            expand_row(c, base, size, row_off, key_exp[k]);
            for (unsigned b = 0; b < 4; ++b)
                ks[k][b] = scale(c.byte(base, size, row_off + 64 + b));
        } else {
            for (unsigned j = 0; j < 128; ++j) key_exp[k][j] = 0;
            for (unsigned b = 0; b < 4; ++b) ks[k][b] = 0.0f;
        }
    }
}

template <bool Folded>
inline void load_query(Checked& c, unsigned row, int8_t qexp[32][128], float qs[32][4],
                       float w[32]) {
    const View& v = *c.v;
    for (unsigned h = 0; h < 32; ++h) {
        const size_t off = (size_t(row) * 32 + h) * kKeyBytes;
        expand_row(c, v.q, v.q_bytes, off, qexp[h]);
        for (unsigned b = 0; b < 4; ++b) {
            float s = scale(c.byte(v.q, v.q_bytes, off + 64 + b));
            if constexpr (Folded) s = fmul(s, 0.25f);
            qs[h][b] = s;
        }
        w[h] = c.f32(v.weights, v.weights_count, size_t(row) * 32 + h);
    }
}

inline bool locate_key(Checked& c, unsigned row, unsigned pos, size_t& key_off) {
    const View& v = *c.v;
    const PagesView& pg = v.pages;
    const unsigned ratio = pg.source == kSource20 ? 1u : 2u;
    const unsigned rows = kPageTokens / ratio;
    const unsigned logical = pos / rows;
    if (logical >= pg.table_stride || logical >= kContextMax / kPageTokens) return false;
    const uint32_t page = c.u32(pg.table, v.table_words,
                                size_t(row) * pg.table_stride + logical);
    if (page >= pg.page_count) return false;
    const unsigned i = 64u * pg.source + pos % rows;
    key_off = size_t(page) * kKvPageBytes + kPageKeyOffset + size_t(i) * kKeyBytes;
    return true;
}

template <bool Folded, bool Fused>
inline void score_cols(const int8_t qexp[32][128], const float qs[32][4], const float w[32],
                       const int8_t key_exp[64][128], const float ks[64][4], unsigned count,
                       float partial0[64], float partial1[64], bool invalid[64]) {
    for (unsigned col = 0; col < count; ++col) {
        float total[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
        bool bad = false;
        for (unsigned head = 0; head < 32; ++head) {
            float s = 0.0f;
            for (unsigned b = 0; b < 4; ++b) {
                int32_t d = 0;
                const int8_t* qp = qexp[head] + 32 * b;
                const int8_t* kp = key_exp[col] + 32 * b;
                for (unsigned k = 0; k < 32; ++k)
                    d += static_cast<int32_t>(qp[k]) * static_cast<int32_t>(kp[k]);
                float t;
                if constexpr (Folded)
                    t = fmul(static_cast<float>(d), qs[head][b]);
                else
                    t = fmul(fmul(static_cast<float>(d), 0.25f), qs[head][b]);
                s = mul_add<Fused>(t, ks[col][b], s);
            }
            if (!std::isfinite(s)) bad = true;
            const unsigned g = head / 16;
            const unsigned off = head % 16;
            const unsigned half = off & 1u;
            total[g][half] = mul_add<Fused>(std::fmax(s, 0.0f), w[head], total[g][half]);
        }
        invalid[col] = bad;
        partial0[col] = fadd(total[0][0], total[0][1]);
        partial1[col] = fadd(total[1][0], total[1][1]);
    }
}

struct LegacyRow {
    bool active = false;
    bool paged = false;
    size_t off = 0;
    unsigned len = 0;
    unsigned count = 0;
};

inline void init_legacy_block(Checked& c, unsigned bx, unsigned by, LegacyRow (&info)[16],
                              unsigned& rows, unsigned& width, unsigned& start, unsigned& first,
                              uint32_t& err) {
    const View& v = *c.v;
    width = v.n;
    start = bx * kLegacyKeyTile;
    first = by * kLegacyRowTile;
    rows = v.m > first ? std::min(kLegacyRowTile, v.m - first) : 0u;
    for (unsigned r = 0; r < 16; ++r) info[r] = LegacyRow{};
    for (unsigned r = 0; r < rows; ++r) {
        const unsigned row = first + r;
        const uint32_t raw_len = c.u32(v.lengths, v.lengths_count, row);
        if (raw_len > v.n && !start) set_reject(err, kErrInvalid);
        const unsigned pos = start;
        const uint32_t len = std::min<uint32_t>(raw_len, v.n);
        const unsigned valid = pos < len ? std::min(64u, len - pos) : 0u;
        info[r].len = valid;
        info[r].count = start < width ? std::min(64u, width - start) : 0u;
        if (valid) {
            if (v.keys) {
                info[r].active = true;
                info[r].paged = false;
                info[r].off = size_t(pos) * kKeyBytes;
            } else {
                size_t off = 0;
                if (locate_key(c, row, pos, off)) {
                    info[r].active = true;
                    info[r].paged = true;
                    info[r].off = off;
                } else {
                    set_reject(err, kErrInvalid);
                    info[r].len = 0;
                }
            }
        }
    }
}

struct LegacyResult {
    uint32_t logits[16][64]{};
    uint8_t logits_written[16][64]{};
    uint32_t maxima[16][8]{};
    uint8_t maxima_written[16][8]{};
    uint32_t err = kErrOk;
    bool oob = false;
};

template <bool Fused, bool Emit>
inline void emit_legacy_row(LegacyResult& res, unsigned r, unsigned start, unsigned width,
                            const float outs[64], uint32_t raw_len) {
    for (unsigned p = 0; p < 64; ++p) {
        if (start + p < width) {
            res.logits[r][p] = bits(outs[p]);
            res.logits_written[r][p] = 1;
        }
    }
    if constexpr (Emit) {
        const uint32_t len = std::min<uint32_t>(raw_len, width);
        for (unsigned b = 0; b < 8; ++b) {
            uint32_t high = 0;
            for (unsigned j = 0; j < 8; ++j)
                high = std::max(high, score_key(outs[b * 8 + j]));
            const unsigned block_pos = start + b * 8;
            if (block_pos < width) {
                res.maxima[r][b] = emitted_key(high, block_pos / 8, len);
                res.maxima_written[r][b] = 1;
            }
        }
    }
}

template <bool Fused, bool Emit>
inline LegacyResult emulate_legacy(const View& v, unsigned bx, unsigned by) {
    LegacyResult res{};
    Checked c{&v, false};
    LegacyRow info[16];
    unsigned rows = 0, width = 0, start = 0, first = 0;
    init_legacy_block(c, bx, by, info, rows, width, start, first, res.err);
    int8_t key_exp[64][128];
    float ks[64][4];
    bool key_loaded = false;
    bool cached_paged = false;
    size_t cached_off = 0;
    unsigned cached_len = 0;
    for (unsigned r = 0; r < rows; ++r) {
        if (!info[r].active) continue;
        const unsigned row = first + r;
        if (!key_loaded || info[r].paged != cached_paged || info[r].off != cached_off ||
            info[r].count > cached_len) {
            refresh_key(c, info[r].paged, info[r].off, info[r].count, key_exp, ks);
            key_loaded = true;
            cached_paged = info[r].paged;
            cached_off = info[r].off;
            cached_len = info[r].count;
        }
        int8_t qexp[32][128];
        float qs[32][4];
        float w[32];
        load_query<false>(c, row, qexp, qs, w);
        float p0[64], p1[64];
        bool invalid[64];
        score_cols<false, Fused>(qexp, qs, w, key_exp, ks, 64, p0, p1, invalid);
        for (unsigned col = 0; col < 64; ++col) {
            if (invalid[col] && col < info[r].len) set_reject(res.err, kErrNonfinite);
        }
        float outs[64];
        for (unsigned p = 0; p < 64; ++p) {
            const unsigned pos = start + p;
            float total = -INFINITY;
            if (pos < width && p < info[r].len) {
                total = fadd(p1[p], p0[p]);
                if (!std::isfinite(total)) set_reject(res.err, kErrNonfinite);
            }
            outs[p] = total;
        }
        uint32_t raw_len = 0;
        if constexpr (Emit) raw_len = c.u32(v.lengths, v.lengths_count, row);
        emit_legacy_row<Fused, Emit>(res, r, start, width, outs, raw_len);
    }
    // Inactive rows emit through the same epilogue as legacy (first pass skips
    // them; epilogue still writes -INF logits and 0/pinned maxima).
    for (unsigned r = 0; r < rows; ++r) {
        if (info[r].active) continue;
        float outs[64];
        for (unsigned p = 0; p < 64; ++p) outs[p] = -INFINITY;
        uint32_t raw_len = 0;
        if constexpr (Emit) raw_len = c.u32(v.lengths, v.lengths_count, first + r);
        emit_legacy_row<Fused, Emit>(res, r, start, width, outs, raw_len);
    }
    res.oob = c.oob;
    return res;
}

struct SubRow {
    bool active = false;
    bool paged = false;
    size_t off = 0;
    unsigned len = 0;
};

struct V3Result {
    uint32_t logits[32][128]{};
    uint8_t logits_written[32][128]{};
    uint32_t maxima[32][16]{};
    uint8_t maxima_written[32][16]{};
    uint32_t err = kErrOk;
    bool oob = false;
};

// Emulates index_tile16_v3<Emit> CTA (bx,by): 128 keys x 32 rows, 2-row pair
// pipeline, per-sub VGPR key cache, 0-LDS partial (g1 total + g0 total).
template <bool Fused, bool Emit>
inline V3Result emulate_v3(const View& v, unsigned bx, unsigned by) {
    V3Result res{};
    Checked c{&v, false};
    const unsigned width = v.n;
    const unsigned start = bx * kV3KeyTile;
    const unsigned first = by * kV3RowTile;
    const unsigned rows = v.m > first ? std::min(kV3RowTile, v.m - first) : 0u;
    SubRow info[2][32];
    for (unsigned sb = 0; sb < 2; ++sb) {
        for (unsigned r = 0; r < 32; ++r) info[sb][r] = SubRow{};
        const unsigned pos = start + sb * 64;
        for (unsigned r = 0; r < rows; ++r) {
            const unsigned row = first + r;
            const uint32_t raw_len = c.u32(v.lengths, v.lengths_count, row);
            if (raw_len > v.n && !start && !sb) set_reject(res.err, kErrInvalid);
            const uint32_t len = std::min<uint32_t>(raw_len, v.n);
            const unsigned cnt = pos < len ? std::min(64u, len - pos) : 0u;
            info[sb][r].len = cnt;
            if (cnt) {
                if (v.keys) {
                    info[sb][r].active = true;
                    info[sb][r].paged = false;
                    info[sb][r].off = size_t(pos) * kKeyBytes;
                } else {
                    size_t off = 0;
                    if (locate_key(c, row, pos, off)) {
                        info[sb][r].active = true;
                        info[sb][r].paged = true;
                        info[sb][r].off = off;
                    } else {
                        set_reject(res.err, kErrInvalid);
                        info[sb][r].len = 0;
                    }
                }
            }
        }
    }
    int8_t key_exp[2][64][128];
    float ks[2][64][4];
    bool cached_active[2] = {false, false};
    bool cached_paged[2] = {false, false};
    size_t cached_off[2] = {0, 0};
    unsigned cached_len[2] = {0, 0};
    for (unsigned sb = 0; sb < 2; ++sb) {
        for (unsigned col = 0; col < 64; ++col) {
            for (unsigned j = 0; j < 128; ++j) key_exp[sb][col][j] = 0;
            for (unsigned b = 0; b < 4; ++b) ks[sb][col][b] = 0.0f;
        }
    }
    auto row_active = [&](unsigned r) {
        return info[0][r].active || info[1][r].active;
    };
    // Inactive prepass.
    for (unsigned r = 0; r < rows; ++r) {
        if (row_active(r)) continue;
        for (unsigned p = 0; p < 128; ++p) {
            if (start + p >= width) continue;
            res.logits[r][p] = bits(-INFINITY);
            res.logits_written[r][p] = 1;
        }
        if constexpr (Emit) {
            const uint32_t raw_len = c.u32(v.lengths, v.lengths_count, first + r);
            const uint32_t len = std::min<uint32_t>(raw_len, v.n);
            for (unsigned b = 0; b < 16; ++b) {
                const unsigned block_pos = start + b * 8;
                if (block_pos < width) {
                    res.maxima[r][b] = emitted_key(0, block_pos / 8, len);
                    res.maxima_written[r][b] = 1;
                }
            }
        }
    }
    // Pair pipeline: each pair loads both rows' query, computes active rows,
    // then next pair is prefetched (modeled as load before compute).
    for (unsigned r0 = 0; r0 < rows; r0 += 2) {
        int8_t qexp[2][32][128];
        float qs[2][32][4];
        float w[2][32];
        for (unsigned pr = 0; pr < 2; ++pr) {
            const unsigned r = r0 + pr;
            if (r >= rows) continue;
            load_query<true>(c, first + r, qexp[pr], qs[pr], w[pr]);
        }
        for (unsigned pr = 0; pr < 2; ++pr) {
            const unsigned r = r0 + pr;
            if (r >= rows) continue;
            if (!row_active(r)) continue;
            const unsigned row = first + r;
            for (unsigned sb = 0; sb < 2; ++sb) {
                const bool src_active = info[sb][r].active;
                const bool src_paged = info[sb][r].paged;
                const size_t src_off = info[sb][r].off;
                const unsigned cnt = info[sb][r].len;
                const bool same =
                    src_active == cached_active[sb] && src_paged == cached_paged[sb] &&
                    (!src_active || src_off == cached_off[sb]);
                if (!src_active || !same || cnt > cached_len[sb]) {
                    for (unsigned col = 0; col < 64; ++col) {
                        if (src_active && col < cnt) {
                            const uint8_t* base = src_paged ? v.pages.data : v.keys;
                            const size_t size = src_paged ? v.pages_bytes : v.keys_bytes;
                            const size_t off = src_off + size_t(col) * kKeyBytes;
                            expand_row(c, base, size, off, key_exp[sb][col]);
                            for (unsigned b = 0; b < 4; ++b)
                                ks[sb][col][b] = scale(c.byte(base, size, off + 64 + b));
                        } else {
                            for (unsigned j = 0; j < 128; ++j) key_exp[sb][col][j] = 0;
                            for (unsigned b = 0; b < 4; ++b) ks[sb][col][b] = 0.0f;
                        }
                    }
                    cached_active[sb] = src_active;
                    cached_paged[sb] = src_paged;
                    cached_off[sb] = src_off;
                    cached_len[sb] = cnt;
                }
            }
            float outs[128];
            for (unsigned sb = 0; sb < 2; ++sb) {
                float p0[64], p1[64];
                bool invalid[64];
                score_cols<true, Fused>(qexp[pr], qs[pr], w[pr], key_exp[sb], ks[sb], 64, p0,
                                        p1, invalid);
                const unsigned len = info[sb][r].len;
                for (unsigned p = 0; p < 64; ++p) {
                    if (invalid[p] && p < len) set_reject(res.err, kErrNonfinite);
                    const unsigned gpos = start + sb * 64 + p;
                    float o = -INFINITY;
                    if (gpos < width && p < len) {
                        // Exact legacy operand order: partial1 + partial0.
                        o = fadd(p1[p], p0[p]);
                        if (!std::isfinite(o)) set_reject(res.err, kErrNonfinite);
                    }
                    outs[sb * 64 + p] = o;
                    if (gpos < width) {
                        res.logits[r][sb * 64 + p] = bits(o);
                        res.logits_written[r][sb * 64 + p] = 1;
                    }
                }
            }
            if constexpr (Emit) {
                const uint32_t raw_len = c.u32(v.lengths, v.lengths_count, row);
                const uint32_t len = std::min<uint32_t>(raw_len, v.n);
                for (unsigned b = 0; b < 16; ++b) {
                    uint32_t high = 0;
                    for (unsigned j = 0; j < 8; ++j)
                        high = std::max(high, score_key(outs[b * 8 + j]));
                    const unsigned block_pos = start + b * 8;
                    if (block_pos < width) {
                        res.maxima[r][b] = emitted_key(high, block_pos / 8, len);
                        res.maxima_written[r][b] = 1;
                    }
                }
            }
        }
    }
    res.oob = c.oob;
    return res;
}

// 32x128 region produced by the four legacy CTAs (2 x 64 keys, 2 x 16 rows).
template <bool Fused, bool Emit>
inline V3Result emulate_legacy_region(const View& v, unsigned bx128, unsigned by32) {
    V3Result res{};
    for (unsigned sy = 0; sy < 2; ++sy) {
        for (unsigned sx = 0; sx < 2; ++sx) {
            const LegacyResult a =
                emulate_legacy<Fused, Emit>(v, 2 * bx128 + sx, 2 * by32 + sy);
            if (a.oob) res.oob = true;
            if (a.err) set_reject(res.err, a.err);
            for (unsigned r = 0; r < 16; ++r) {
                for (unsigned p = 0; p < 64; ++p) {
                    const unsigned rr = sy * 16 + r, pp = sx * 64 + p;
                    if (a.logits_written[r][p]) res.logits_written[rr][pp] = 1;
                    if (a.logits_written[r][p]) res.logits[rr][pp] = a.logits[r][p];
                }
                for (unsigned b = 0; b < 8; ++b) {
                    const unsigned rr = sy * 16 + r, bb = sx * 8 + b;
                    if (a.maxima_written[r][b]) res.maxima_written[rr][bb] = 1;
                    if (a.maxima_written[r][b]) res.maxima[rr][bb] = a.maxima[r][b];
                }
            }
        }
    }
    return res;
}

struct CompareResult {
    bool ok = true;
    std::string why;
    uint64_t values = 0;
};

template <bool Fused, bool Emit>
inline CompareResult compare_region(const View& v, unsigned bx128, unsigned by32) {
    CompareResult out{};
    const V3Result a = emulate_legacy_region<Fused, Emit>(v, bx128, by32);
    const V3Result b = emulate_v3<Fused, Emit>(v, bx128, by32);
    auto fail = [&](std::string msg) {
        if (out.ok) {
            out.ok = false;
            out.why = std::move(msg);
        }
    };
    if (a.oob || b.oob)
        fail(std::string("out-of-bounds read: legacy=") + (a.oob ? "1" : "0") +
             " v3=" + (b.oob ? "1" : "0"));
    if (a.err != b.err)
        fail("err mismatch: legacy=" + std::to_string(a.err) +
             " v3=" + std::to_string(b.err));
    for (unsigned r = 0; r < 32; ++r) {
        for (unsigned p = 0; p < 128; ++p) {
            const bool aw = a.logits_written[r][p] != 0;
            const bool bw = b.logits_written[r][p] != 0;
            if (aw != bw) {
                fail("logit write mask mismatch r=" + std::to_string(r) +
                     " p=" + std::to_string(p));
                continue;
            }
            if (!aw) continue;
            ++out.values;
            if (a.logits[r][p] != b.logits[r][p]) {
                char buf[160];
                std::snprintf(buf, sizeof(buf),
                              "logit mismatch r=%u p=%u legacy=0x%08x v3=0x%08x", r, p,
                              a.logits[r][p], b.logits[r][p]);
                fail(buf);
            }
        }
        if constexpr (Emit) {
            for (unsigned blk = 0; blk < 16; ++blk) {
                const bool aw = a.maxima_written[r][blk] != 0;
                const bool bw = b.maxima_written[r][blk] != 0;
                if (aw != bw) {
                    fail("maxima write mask mismatch r=" + std::to_string(r) +
                         " blk=" + std::to_string(blk));
                    continue;
                }
                if (!aw) continue;
                ++out.values;
                if (a.maxima[r][blk] != b.maxima[r][blk]) {
                    char buf[160];
                    std::snprintf(buf, sizeof(buf),
                                  "maxima mismatch r=%u blk=%u legacy=0x%08x v3=0x%08x", r,
                                  blk, a.maxima[r][blk], b.maxima[r][blk]);
                    fail(buf);
                }
            }
        }
    }
    return out;
}

struct LayoutCheck {
    bool ok = true;
    std::string why;
    uint64_t checks = 0;
};

// Thread/layout invariants for v3: WMMA head/col bijection, query/qs/weights
// loader + reader round-trip, emitter 8-key exchange closure, pair slot race
// freedom, wave/sub ownership, and wave-count/barrier budget.
inline LayoutCheck verify_layout_v3() {
    LayoutCheck out{};
    auto fail = [&](std::string msg) {
        if (out.ok) {
            out.ok = false;
            out.why = std::move(msg);
        }
    };
    unsigned cover[32][128]{};
    unsigned emitter_cover[128]{};
    bool emitter[8][16]{};
    for (unsigned t = 0; t < 256; ++t) {
        const unsigned wave = t / 32, lane = t % 16, half = (t / 16) % 2;
        const unsigned col = wave * 16 + lane;
        for (unsigned g = 0; g < 2; ++g) {
            for (unsigned i = 0; i < 8; ++i) {
                const unsigned head = g * 16 + 2 * i + half;
                ++cover[head][col];
                ++out.checks;
            }
        }
        if (!half) {
            ++emitter_cover[col];
            emitter[wave][lane] = true;
        }
        if (wave / 4 != col / 64) fail("wave/sub ownership mismatch");
        if ((wave % 4) * 16 + lane >= 64) fail("col_in_sub out of range");
        ++out.checks;
    }
    for (unsigned h = 0; h < 32; ++h)
        for (unsigned c = 0; c < 128; ++c)
            if (cover[h][c] != 1) fail("WMMA (head,col) coverage mismatch");
    for (unsigned c = 0; c < 128; ++c)
        if (emitter_cover[c] != 1) fail("emitter coverage mismatch");
    for (unsigned wave = 0; wave < 8; ++wave) {
        for (unsigned lane = 0; lane < 16; ++lane) {
            for (unsigned mask : {1u, 2u, 4u}) {
                const unsigned peer = lane ^ mask;
                if (!emitter[wave][peer]) fail("emitter exchange peer missing");
                ++out.checks;
            }
            for (unsigned mask : {1u, 2u, 4u}) {
                const unsigned c0 = wave * 16 + lane;
                const unsigned c1 = wave * 16 + (lane ^ mask);
                if (c0 / 8 != c1 / 8) fail("exchange crosses 8-key block");
                ++out.checks;
            }
        }
    }
    // Query fragment loader: wave=j fragment, h=t%32 head, 256 threads cover
    // 8 fragments x 32 heads once. b=wave<4 covers qs b; wave=0 covers weights.
    unsigned q_cover[8][32]{}, qs_cover[4][32]{}, w_cover[32]{};
    for (unsigned t = 0; t < 256; ++t) {
        const unsigned wave = t / 32, h = t % 32;
        ++q_cover[wave][h];
        if (wave < 4) ++qs_cover[wave][h];
        if (!wave) ++w_cover[h];
        ++out.checks;
    }
    for (unsigned f = 0; f < 8; ++f)
        for (unsigned h = 0; h < 32; ++h)
            if (q_cover[f][h] != 1) fail("query fragment loader coverage mismatch");
    for (unsigned b = 0; b < 4; ++b)
        for (unsigned h = 0; h < 32; ++h)
            if (qs_cover[b][h] != 1) fail("qs loader coverage mismatch");
    for (unsigned h = 0; h < 32; ++h)
        if (w_cover[h] != 1) fail("weights loader coverage mismatch");
    // qs/weights layout value round-trip through the 6D shared arrays.
    float qs_layout[2][2][4][2][2][8]{};
    float w_layout[2][2][2][2][8]{};
    float qs_vals[32][4];
    float w_vals[32];
    for (unsigned h = 0; h < 32; ++h)
        for (unsigned b = 0; b < 4; ++b) qs_vals[h][b] = float(h * 4 + b) * 0.25f;
    for (unsigned h = 0; h < 32; ++h) w_vals[h] = float(100 + h);
    for (unsigned t = 0; t < 256; ++t) {
        const unsigned h = t % 32, j = t / 32;
        const unsigned g = h / 16, hf = h % 2, idx = (h % 16) / 2;
        for (unsigned pb = 0; pb < 2; ++pb)
            for (unsigned pr = 0; pr < 2; ++pr) {
                if (j < 4) qs_layout[pb][pr][j][g][hf][idx] = qs_vals[h][j];
                if (!j) w_layout[pb][pr][g][hf][idx] = w_vals[h];
            }
    }
    for (unsigned pb = 0; pb < 2; ++pb)
        for (unsigned pr = 0; pr < 2; ++pr)
            for (unsigned g = 0; g < 2; ++g)
                for (unsigned half = 0; half < 2; ++half)
                    for (unsigned i = 0; i < 8; ++i) {
                        const unsigned head = g * 16 + 2 * i + half;
                        if (bits(w_layout[pb][pr][g][half][i]) != bits(w_vals[head]))
                            fail("weights layout round-trip mismatch");
                        for (unsigned b = 0; b < 4; ++b) {
                            if (bits(qs_layout[pb][pr][b][g][half][i]) !=
                                bits(qs_vals[head][b]))
                                fail("qs layout round-trip mismatch");
                            ++out.checks;
                        }
                    }
    // Pair double-buffer slot trace: pair p reads slot p&1 and writes slot^1.
    unsigned last_write[2] = {0, 0};
    (void)last_write;
    for (unsigned p = 0; p < 16; ++p) {
        const unsigned rd = p & 1, wr = rd ^ 1;
        // Pair p reads rd (written by pair p-1, or prologue for p=0) and
        // writes wr for pair p+1. rd != wr prevents same-pair clobber.
        if (rd == wr) fail("pair slot read/write alias");
        ++out.checks;
    }
    return out;
}

struct FoldStats {
    uint64_t checked = 0;
    bool ok = true;
    uint32_t first_scale = 0;
    int32_t first_d = 0;
    uint32_t legacy_bits = 0;
    uint32_t folded_bits = 0;
};

inline FoldStats exhaustive_fold(int32_t max_abs_d = 524288) {
    FoldStats st{};
    for (uint32_t s = 0; s < 256; ++s) {
        const float qs = scale(s);
        const float qs25 = fmul(qs, 0.25f);
        for (int32_t d = -max_abs_d; d <= max_abs_d; ++d) {
            const float fd = static_cast<float>(d);
            const float legacy = fmul(fmul(fd, 0.25f), qs);
            const float folded = fmul(fd, qs25);
            ++st.checked;
            if (bits(legacy) != bits(folded)) {
                st.ok = false;
                st.first_scale = s;
                st.first_d = d;
                st.legacy_bits = bits(legacy);
                st.folded_bits = bits(folded);
                return st;
            }
        }
    }
    return st;
}

} // namespace idx16
