// Bit-exact C++20 CPU oracle and edge-case verifier for
// index_tile<16, false, true, 1> (hm_index_iu8_with_maxima, Rows=16 KTile=1).
//
// Models both the legacy kernel in cand-c-v4b-cross/src/kernels/hip/index.hip and
// the optimized v2 kernel (resident key/ks VGPRs, async query prefetch, 512 B
// partial[2][64], folded qs*0.25f, uniform qs/weights layout, fused emission).
// All FP32 operations are emulated at IEEE-754 binary32 granularity; the
// template parameter Fused selects FMA contraction (v_fma_f32/v_fmac_f32) or
// separate multiply/add (both are tested). Bounds-checked reads verify that
// neither kernel performs speculative out-of-bounds key or query accesses.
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
constexpr uint32_t kRowTile = 16;
constexpr uint32_t kKeyTile = 64;
constexpr uint32_t kBlocksPerTile = kKeyTile / 8;

inline uint32_t bits(float x) { return std::bit_cast<uint32_t>(x); }
inline float from_bits(uint32_t u) { return std::bit_cast<float>(u); }
inline float fmul(float a, float b) { return a * b; }
inline float fadd(float a, float b) { return a + b; }

// FMA contraction model. Non-fused mode uses an empty asm barrier to stop the
// host compiler from fusing the multiply into the following add.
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

// Exact copy of formats.hpp index_bytes (host perm implementation).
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
    // Buffer capacities for bounds-checked reads (in bytes/elements).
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

// Fragment expansion for one 68-byte row: 64 packed bytes -> 128 int8 operands,
// matching fragment() + v_wmma_i32_16x16x16_iu8_w32 byte order.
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

struct RowInfo {
    bool active = false;
    bool paged = false;
    size_t off = 0;
    unsigned count = 0; // min(64, n - start)
    unsigned len = 0;   // lengths[r] clamped to the tile
};

inline void init_block(Checked& c, unsigned bx, unsigned by, RowInfo (&info)[kRowTile],
                       unsigned& rows, unsigned& width, unsigned& start, unsigned& first,
                       uint32_t& err) {
    const View& v = *c.v;
    width = v.n;
    start = bx * kKeyTile;
    first = by * kRowTile;
    rows = v.m > first ? std::min(kRowTile, v.m - first) : 0u;
    for (unsigned r = 0; r < kRowTile; ++r) info[r] = RowInfo{};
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

// Computes group partial totals and per-column nonfinite flags for one row.
// Folded=false: qs holds raw scale() and term = (d * .25f) * qs * ks.
// Folded=true : qs holds scale() * .25f and term = (d * qs) * ks.
template <bool Folded, bool Fused>
inline void score_row(const int8_t qexp[32][128], const float qs[32][4], const float w[32],
                      const int8_t key_exp[64][128], const float ks[64][4],
                      float partial0[64], float partial1[64], bool invalid[64]) {
    for (unsigned col = 0; col < 64; ++col) {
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

struct BlockResult {
    uint32_t logits[kRowTile][kKeyTile]{};
    uint8_t logits_written[kRowTile][kKeyTile]{};
    uint32_t maxima[kRowTile][kBlocksPerTile]{};
    uint8_t maxima_written[kRowTile][kBlocksPerTile]{};
    uint32_t err = kErrOk;
    bool oob = false;
};

template <bool Emit>
inline void emit_row(BlockResult& res, unsigned r, unsigned start, unsigned width,
                     const float outs[64], uint32_t len_value) {
    for (unsigned p = 0; p < 64; ++p) {
        if (start + p < width) {
            res.logits[r][p] = bits(outs[p]);
            res.logits_written[r][p] = 1;
        }
    }
    if constexpr (Emit) {
        const uint32_t len = std::min<uint32_t>(len_value, width);
        for (unsigned b = 0; b < kBlocksPerTile; ++b) {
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

// Emulates the verbatim legacy index_tile<16, false, Emit, 1> CTA (bx, by).
template <bool Fused, bool Emit>
inline BlockResult emulate_legacy(const View& v, unsigned bx, unsigned by) {
    BlockResult res{};
    Checked c{&v, false};
    RowInfo info[kRowTile];
    unsigned rows = 0, width = 0, start = 0, first = 0;
    init_block(c, bx, by, info, rows, width, start, first, res.err);

    float partial[2][kRowTile][kKeyTile]{};
    int8_t key_exp[64][128];
    float ks[64][4];
    bool key_loaded = false;
    bool cached_paged = false;
    size_t cached_off = 0;
    unsigned cached_len = 0;
    for (unsigned r = 0; r < rows; ++r) {
        if (!info[r].active) continue;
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
        load_query<false>(c, first + r, qexp, qs, w);
        float p0[64], p1[64];
        bool invalid[64];
        score_row<false, Fused>(qexp, qs, w, key_exp, ks, p0, p1, invalid);
        for (unsigned col = 0; col < 64; ++col) {
            if (invalid[col] && col < info[r].len) set_reject(res.err, kErrNonfinite);
            partial[0][r][col] = p0[col];
            partial[1][r][col] = p1[col];
        }
    }
    for (unsigned r = 0; r < rows; ++r) {
        const unsigned row = first + r;
        float outs[64];
        for (unsigned p = 0; p < 64; ++p) {
            float total = -INFINITY;
            const unsigned pos = start + p;
            if (pos < width && info[r].active && p < info[r].len) {
                total = fadd(partial[1][r][p], partial[0][r][p]);
                if (!std::isfinite(total)) set_reject(res.err, kErrNonfinite);
            }
            outs[p] = total;
        }
        uint32_t len_value = 0;
        if constexpr (Emit) len_value = c.u32(v.lengths, v.lengths_count, row);
        emit_row<Emit>(res, r, start, width, outs, len_value);
    }
    res.oob = c.oob;
    return res;
}

// Emulates the optimized v2 index_tile<16, false, Emit, 1> CTA (bx, by).
template <bool Fused, bool Emit>
inline BlockResult emulate_v2(const View& v, unsigned bx, unsigned by) {
    BlockResult res{};
    Checked c{&v, false};
    RowInfo info[kRowTile];
    unsigned rows = 0, width = 0, start = 0, first = 0;
    init_block(c, bx, by, info, rows, width, start, first, res.err);

    float partial[2][kKeyTile]{};
    unsigned slot = 0;
    int8_t key_exp[64][128];
    float ks[64][4];
    bool key_loaded = false;
    bool cached_paged = false;
    size_t cached_off = 0;
    unsigned cached_len = 0;

    for (unsigned r = 0; r < rows; ++r) {
        const unsigned row = first + r;
        if (!info[r].active) {
            float outs[64];
            for (unsigned p = 0; p < 64; ++p) outs[p] = -INFINITY;
            uint32_t len_value = 0;
            if constexpr (Emit) len_value = c.u32(v.lengths, v.lengths_count, row);
            emit_row<Emit>(res, r, start, width, outs, len_value);
            continue;
        }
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
        load_query<true>(c, row, qexp, qs, w);
        float p0[64], p1[64];
        bool invalid[64];
        score_row<true, Fused>(qexp, qs, w, key_exp, ks, p0, p1, invalid);
        for (unsigned col = 0; col < 64; ++col) {
            if (invalid[col] && col < info[r].len) set_reject(res.err, kErrNonfinite);
            partial[slot][col] = p0[col];
        }
        float outs[64];
        for (unsigned p = 0; p < 64; ++p) {
            const unsigned pos = start + p;
            float total = -INFINITY;
            if (pos < width && p < info[r].len) {
                total = fadd(p1[p], partial[slot][p]);
                if (!std::isfinite(total)) set_reject(res.err, kErrNonfinite);
            }
            outs[p] = total;
        }
        uint32_t len_value = 0;
        if constexpr (Emit) len_value = c.u32(v.lengths, v.lengths_count, row);
        emit_row<Emit>(res, r, start, width, outs, len_value);
        slot ^= 1;
    }
    res.oob = c.oob;
    return res;
}

struct CompareResult {
    bool ok = true;
    std::string why;
    uint64_t values = 0;
};

template <bool Fused, bool Emit>
inline CompareResult compare_block(const View& v, unsigned bx, unsigned by) {
    CompareResult out{};
    const BlockResult a = emulate_legacy<Fused, Emit>(v, bx, by);
    const BlockResult b = emulate_v2<Fused, Emit>(v, bx, by);
    auto fail = [&](std::string msg) {
        if (out.ok) {
            out.ok = false;
            out.why = std::move(msg);
        }
    };
    if (a.oob || b.oob)
        fail("out-of-bounds read: legacy=" + std::string(a.oob ? "1" : "0") +
             " v2=" + std::string(b.oob ? "1" : "0"));
    if (a.err != b.err)
        fail("err mismatch: legacy=" + std::to_string(a.err) + " v2=" + std::to_string(b.err));
    const unsigned start = bx * kKeyTile;
    const unsigned first = by * kRowTile;
    const unsigned width = v.n;
    const unsigned rows = v.m > first ? std::min(kRowTile, v.m - first) : 0u;
    for (unsigned r = 0; r < kRowTile; ++r) {
        for (unsigned p = 0; p < kKeyTile; ++p) {
            const bool aw = a.logits_written[r][p] != 0;
            const bool bw = b.logits_written[r][p] != 0;
            if (aw != bw) {
                fail("logit write mask mismatch r=" + std::to_string(r) + " p=" + std::to_string(p));
                continue;
            }
            if (!aw) continue;
            if (r >= rows || start + p >= width) {
                fail("logit written outside tile bounds r=" + std::to_string(r) +
                     " p=" + std::to_string(p));
            }
            ++out.values;
            if (a.logits[r][p] != b.logits[r][p]) {
                char buf[128];
                std::snprintf(buf, sizeof(buf),
                              "logit mismatch r=%u p=%u legacy=0x%08x v2=0x%08x", r, p,
                              a.logits[r][p], b.logits[r][p]);
                fail(buf);
            }
        }
        if constexpr (Emit) {
            for (unsigned blk = 0; blk < kBlocksPerTile; ++blk) {
                const bool aw = a.maxima_written[r][blk] != 0;
                const bool bw = b.maxima_written[r][blk] != 0;
                if (aw != bw) {
                    fail("maxima write mask mismatch r=" + std::to_string(r) +
                         " blk=" + std::to_string(blk));
                    continue;
                }
                if (!aw) continue;
                if (r >= rows || start + blk * 8 >= width) {
                    fail("maxima written outside tile bounds r=" + std::to_string(r) +
                         " blk=" + std::to_string(blk));
                }
                ++out.values;
                if (a.maxima[r][blk] != b.maxima[r][blk]) {
                    char buf[128];
                    std::snprintf(buf, sizeof(buf),
                                  "maxima mismatch r=%u blk=%u legacy=0x%08x v2=0x%08x", r, blk,
                                  a.maxima[r][blk], b.maxima[r][blk]);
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

// Verifies the thread/layout invariants used by v2: WMMA accumulator coverage,
// qs/weights [slot][b][group][half][8] load/store mapping, partial writer and
// emitter column coverage, and 8-lane exchange closure inside active emitters.
inline LayoutCheck verify_layout() {
    LayoutCheck out{};
    auto fail = [&](std::string msg) {
        if (out.ok) {
            out.ok = false;
            out.why = std::move(msg);
        }
    };
    unsigned cover[32][64]{};
    unsigned qs_cover[4][32]{};
    unsigned weights_cover[32]{};
    unsigned writer_cover[64]{};
    unsigned emitter_cover[64]{};
    bool emitter[8][32]{};
    for (unsigned t = 0; t < 256; ++t) {
        const unsigned lane = t % 16, half = (t / 16) % 2, group = (t / 32) % 2;
        const unsigned cg = t / 64;
        const unsigned col = cg * 16 + lane;
        const unsigned h = t % 32, j = t / 32;
        for (unsigned i = 0; i < 8; ++i) {
            const unsigned head = group * 16 + 2 * i + half;
            ++cover[head][col];
            ++out.checks;
        }
        if (j < 4) {
            ++qs_cover[j][h];
            ++out.checks;
        }
        if (!j) {
            ++weights_cover[h];
            ++out.checks;
        }
        if (!half && group == 0) ++writer_cover[col];
        if (!half && group == 1) {
            ++emitter_cover[col];
            emitter[t / 32][lane] = true;
        }
    }
    for (unsigned h = 0; h < 32; ++h)
        for (unsigned c = 0; c < 64; ++c) {
            if (cover[h][c] != 1) fail("WMMA (head,col) coverage mismatch");
            ++out.checks;
        }
    for (unsigned b = 0; b < 4; ++b)
        for (unsigned h = 0; h < 32; ++h)
            if (qs_cover[b][h] != 1) fail("qs loader coverage mismatch");
    for (unsigned h = 0; h < 32; ++h)
        if (weights_cover[h] != 1) fail("weights loader coverage mismatch");
    for (unsigned c = 0; c < 64; ++c) {
        if (writer_cover[c] != 1) fail("partial writer coverage mismatch");
        if (emitter_cover[c] != 1) fail("emitter coverage mismatch");
    }
    // Emitter 8-lane exchange blocks stay fully active and aligned.
    for (unsigned wave = 1; wave < 8; wave += 2) {
        for (unsigned lane = 0; lane < 16; ++lane) {
            if (!emitter[wave][lane]) fail("inactive emitter lane in exchange group");
            for (unsigned mask : {1u, 2u, 4u}) {
                const unsigned peer = lane ^ mask;
                if (!emitter[wave][peer]) fail("active emitter exchange peer missing");
                ++out.checks;
            }
        }
        for (unsigned lane = 0; lane < 16; ++lane) {
            const unsigned c0 = (wave / 2) * 16 + lane;
            const unsigned c1 = (wave / 2) * 16 + (lane ^ 4u);
            if (c0 / 8 != c1 / 8) fail("exchange block crosses 8-key boundary");
        }
    }
    // Value round-trip through the uniform qs/weights layout.
    float qs_layout[4][2][2][8]{};
    float w_layout[2][2][8]{};
    float qs_vals[4][32];
    float w_vals[32];
    for (unsigned b = 0; b < 4; ++b)
        for (unsigned h = 0; h < 32; ++h) qs_vals[b][h] = float(b * 32 + h);
    for (unsigned h = 0; h < 32; ++h) w_vals[h] = float(100 + h);
    for (unsigned t = 0; t < 256; ++t) {
        const unsigned h = t % 32, j = t / 32;
        const unsigned g = h / 16, hf = h % 2, idx = (h % 16) / 2;
        if (j < 4) qs_layout[j][g][hf][idx] = qs_vals[j][h];
        if (!j) w_layout[g][hf][idx] = w_vals[h];
    }
    for (unsigned t = 0; t < 256; ++t) {
        const unsigned group = (t / 32) % 2, half = (t / 16) % 2;
        for (unsigned b = 0; b < 4; ++b)
            for (unsigned i = 0; i < 8; ++i) {
                const unsigned head = group * 16 + 2 * i + half;
                if (bits(qs_layout[b][group][half][i]) != bits(qs_vals[b][head]))
                    fail("qs layout round-trip mismatch");
                ++out.checks;
            }
        for (unsigned i = 0; i < 8; ++i) {
            const unsigned head = group * 16 + 2 * i + half;
            if (bits(w_layout[group][half][i]) != bits(w_vals[head]))
                fail("weights layout round-trip mismatch");
            ++out.checks;
        }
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

// Exhaustive proof over all 256 UE8M0 codes and |d| <= 524288:
// ((float(d) * .25f) * qs) bit-equals (float(d) * (qs * .25f)).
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
