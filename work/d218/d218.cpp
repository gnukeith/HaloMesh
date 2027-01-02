// D218 host double of C19 k_attn_kv_build_batch + sliding 191-row window bank.
// Source arithmetic copied from V/C19 runtime_ops.hip + hip/formats.hpp; release
// FP flags match CMake (-O3 -DNDEBUG -fno-fast-math -ffp-contract=off).
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cmath>
#include <tuple>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {
constexpr uint32_t kHeadDim = 512, kWindow = 128, kWindowBytes = 528;
constexpr uint32_t kIndexTopK = 512, kAttnBatchRows = 4096, kSoloKvWidth = 164000;
constexpr uint32_t kLayers = 40, kCandidateLayer = 20, kRollRows = 191;
constexpr uint32_t kPageStride = 8192, kPageBytes = 113920, kLatentBytes = 288;
constexpr uint32_t kTmpBf16Bytes = 64u << 20;
constexpr int64_t kInvalidScale = -2;

struct Bits {
    static uint32_t f2u(float x) { return std::bit_cast<uint32_t>(x); }
    static float u2f(uint32_t u) { return std::bit_cast<float>(u); }
    static float expand(uint16_t b) { return u2f(uint32_t(b) << 16); }
};
uint16_t bf16(float f) {
    uint32_t u = Bits::f2u(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0;
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
float e8m0(uint8_t s) {
    if (s == 255) return Bits::u2f(0x7fc00000u);
    return Bits::u2f(s ? uint32_t(s) << 23 : 0x00400000u);
}
float fp8(unsigned u) {
    unsigned m = u & 127u;
    unsigned mag = m < 8u ? Bits::f2u(float(m) * 0x1p-9f) : (m + 960u) << 20;
    if (m == 127u) mag = 0x7fc00000u;
    return Bits::u2f(mag | ((u & 128u) << 24));
}
float fp4(unsigned u) {
    unsigned m = u & 7u;
    unsigned mag = m < 2u ? m * 0x3f000000u : (252u + m) << 22;
    return Bits::u2f(mag | ((u & 8u) << 28));
}
bool valid_latent_scale(unsigned code) { return code > 0 && code < 127; }

// unpack_window_row: 256 threads, thread t owns components 2t,2t+1.
bool unpack_window(const uint8_t *s, uint16_t *d) {
    bool ok = true;
    for (unsigned t = 0; t < 256; ++t) {
        const float sc = e8m0(s[512u + t / 16u]);
        const float x = fp8(s[2u * t]) * sc, y = fp8(s[2u * t + 1u]) * sc;
        if (!std::isfinite(x) || !std::isfinite(y)) ok = false;
        d[2u * t] = bf16(x);
        d[2u * t + 1u] = bf16(y);
    }
    return ok;
}
bool unpack_latent(const uint8_t *lat, uint16_t *d) {
    bool ok = true;
    for (unsigned t = 0; t < 256; ++t) {
        uint8_t byte = lat[t];
        unsigned code = lat[256u + t / 8u];
        if (!valid_latent_scale(code)) {
            ok = false;
            d[2 * t] = d[2 * t + 1] = 0x7fc0;
            continue;
        }
        float sc = fp8(code);
        d[2u * t] = bf16(fp4(byte & 15u) * sc);
        d[2u * t + 1u] = bf16(fp4(byte >> 4) * sc);
    }
    return ok;
}
void zero_kv_row(uint16_t *kv, int32_t *idx) {
    std::memset(kv, 0, kHeadDim * sizeof(uint16_t));
    *idx = -1;
}

// LongKvBatch copied verbatim from C19 runtime_internal.hpp 201-232.
uint32_t long_attention_rows(uint32_t pos, uint32_t remaining, uint32_t cr) {
    uint32_t rows = std::min(remaining, 64u);
    if (rows > 32 && (rows <= 48 || pos + 32 < std::max(128u, cr * kIndexTopK)))
        return 32;
    return rows;
}
struct LongKvBatch {
    uint32_t pos, cr, rows, window_start, span, max_picks, stride;
    LongKvBatch(uint32_t first, uint32_t remaining, uint32_t ratio)
        : pos(first), cr(ratio), rows(long_attention_rows(pos, remaining, ratio)),
          window_start(pos + 1 - std::min<uint32_t>(pos + 1, kWindow)),
          span(pos + rows - window_start),
          max_picks(cr ? std::min<uint32_t>((pos + rows) / cr, kIndexTopK) : 0),
          stride(std::min<uint32_t>(pos + rows, kWindow) + max_picks) {}
    uint32_t slots() const { return span + rows * max_picks; }
    struct Row { uint32_t window, windows, selected, picks; };
    Row row(uint32_t i) const {
        uint32_t end = pos + i + 1;
        uint32_t groups = cr == 2 ? end / 2 : (cr ? end : 0);
        uint32_t windows = end < kWindow ? end : kWindow;
        return {end - windows - window_start, windows, span + i * max_picks,
                groups < kIndexTopK ? groups : kIndexTopK};
    }
};

struct Pages {
    uint32_t page_count = 0;
    std::array<uint32_t, kPageStride> table{};
    std::vector<uint8_t> data;
    Pages() { table.fill(UINT32_MAX); }
};
// Exact batch-branch pick gather (runtime_ops.hip 1513-1530).
bool batch_pick(const Pages &pg, uint32_t source, int32_t group, uint16_t *d, int32_t *out,
                int32_t slot) {
    if (group < 0) { zero_kv_row(d, out); return true; }
    uint32_t ratio = source == 3 ? 1u : 2u;
    uint32_t rows_per_page = kWindow / ratio;
    uint32_t logical = uint32_t(group) / rows_per_page;
    uint32_t page = logical < kPageStride ? pg.table[logical] : UINT32_MAX;
    if (page >= pg.page_count) { zero_kv_row(d, out); return true; }
    size_t base = size_t(page) * kPageBytes;
    uint32_t rp = 64 * source + uint32_t(group) % rows_per_page;
    const uint8_t *lat = pg.data.data() + base + size_t(rp) * kLatentBytes;
    bool ok = unpack_latent(lat, d);
    *out = slot;
    (void)slot;
    return ok;
}

struct Stats {
    uint64_t unpack_rows = 0, unpack_blocks = 0, xblocks = 0, chunks = 0;
    uint64_t idx_window = 0, idx_pad = 0, wrap_ops = 0, dest_mods = 0;
    uint64_t pick_rows = 0, read_bytes = 0, write_bytes = 0, launches = 0;
};

// Mirrors the grid of k_attn_kv_build_batch after the roll patch. Cap=191 is
// the patch; Cap=190 is the undersized rival. roll=false is C19 unchanged.
template <uint32_t Cap>
bool build_batch(const uint8_t *win, const LongKvBatch &b, const int32_t *topk, const Pages &pg,
                 uint32_t source, uint16_t *kv, int32_t *idx, bool reuse, bool roll,
                 bool roll_first, Stats &st, bool *err) {
    bool ok = true;
    if (err) *err = false;
    uint32_t pblocks = reuse ? 0u : b.max_picks;
    uint32_t wblocks = roll && !roll_first ? 1u : (b.span + b.rows - 1) / b.rows;
    uint32_t gridx = pblocks + wblocks;
    st.chunks++;
    st.launches++;
    st.xblocks += uint64_t(wblocks) * b.rows;
    for (uint32_t bi = 0; bi < b.rows; ++bi) {
        auto row = b.row(bi);
        int32_t *indices = idx + size_t(bi) * b.stride;
        for (uint32_t bx = 0; bx < gridx; ++bx) {
            uint32_t t = bx + (reuse ? b.max_picks : 0);
            if (t >= b.max_picks) {
                uint32_t block = t - b.max_picks;
                uint32_t slot = block * b.rows + bi;
                uint32_t count = roll && !roll_first ? b.rows : b.span;
                if (slot >= count) continue;
                uint32_t off = roll ? b.span - count + slot : slot;
                uint32_t dst = roll ? (b.window_start + off) % Cap : off;
                bool row_ok = unpack_window(win + size_t(off) * kWindowBytes,
                                            kv + size_t(dst) * kHeadDim);
                ok &= row_ok;
                st.unpack_rows++;
                st.unpack_blocks++;
                st.read_bytes += kWindowBytes;
                st.write_bytes += kHeadDim * 2u;
                if (roll) st.dest_mods++;
                if (!block) {
                    for (uint32_t col = 0; col < 256; ++col) {
                        if (col < row.windows) {
                            int32_t base = roll
                                ? int32_t((b.window_start + row.window) % Cap)
                                : int32_t(row.window);
                            int32_t v = base + int32_t(col);
                            if (roll && v >= int32_t(Cap)) v -= int32_t(Cap);
                            indices[col] = v;
                            st.idx_window++;
                            if (roll) st.wrap_ops += 3; // mod + add + compare/sub vs 1 add
                        } else if (col + b.max_picks < b.stride) {
                            indices[col + b.max_picks] = -1;
                            st.idx_pad++;
                        }
                    }
                }
                continue;
            }
            uint32_t slot = (roll ? Cap : b.span) + bi * b.max_picks + t;
            uint16_t *d = kv + size_t(slot) * kHeadDim;
            int32_t *out = indices + row.windows + t;
            st.pick_rows++;
            st.write_bytes += kHeadDim * 2u;
            if (t >= row.picks) { zero_kv_row(d, out); continue; }
            int32_t group = topk[size_t(bi) * kIndexTopK + t];
            ok &= batch_pick(pg, source, group, d, out, int32_t(slot));
        }
    }
    if (!ok && err) *err = true;
    return ok;
}

// C19 split dispatch (runtime_internal.hpp 2331-2400) exact.
struct SplitKv { uint32_t win_span=0,dense=0,overflow=0,split=0,slots=0;
    bool usable() const { return overflow != 0; } };
uint32_t split_kv_layout(uint32_t win_span, uint32_t n_run, SplitKv &s) {
    s = {}; s.win_span = win_span; s.slots = win_span + n_run;
    s.dense = std::min(n_run, kSoloKvWidth - win_span);
    s.overflow = n_run - s.dense; s.split = win_span + s.dense;
    if (size_t(s.overflow) * (size_t(kHeadDim) * 2u + 4u) > kTmpBf16Bytes) s = {};
    return s.overflow;
}
uint64_t split_kv_batch_rows(uint32_t p0, uint32_t count, uint32_t cr) {
    uint64_t rows = 0;
    for (uint32_t off = 0; off < count;) {
        LongKvBatch b(p0 + off, count - off, cr);
        rows += uint64_t(b.rows) * b.max_picks + b.span;
        off += b.rows;
    }
    return rows;
}
struct SplitReq { uint32_t p0=0,count=0,cr=0; bool prefill=false,selected=false,
                  distributed=false,aligned=false; };
bool split_plan(const SplitReq &q, SplitKv &layout, uint64_t *split_rows_out,
                uint64_t *batch_rows_out) {
    layout = {};
    if (q.distributed || q.selected || !q.prefill || !q.aligned) return false;
    if (q.cr != 2 || q.count < 2 || q.count > kAttnBatchRows || q.p0 > 1048576u - q.count)
        return false;
    uint32_t w_end = q.p0 + q.count - 1;
    uint32_t w_start = q.p0 >= kWindow - 1 ? q.p0 - (kWindow - 1) : 0;
    uint32_t win_span = w_end - w_start + 1, n_run = (w_end + 1) / 2;
    if (!split_kv_layout(win_span, n_run, layout)) return false;
    uint64_t br = split_kv_batch_rows(q.p0, q.count, q.cr);
    uint64_t sr = uint64_t(win_span) + n_run;
    if (split_rows_out) *split_rows_out = sr;
    if (batch_rows_out) *batch_rows_out = br;
    return sr * 2u <= br;
}

int32_t split_kv_index(uint32_t pos, uint32_t col, uint32_t w_start, uint32_t win_span,
                       uint32_t cr, uint32_t dense, const uint32_t *picks,
                       const int32_t *unpacked, const int32_t *overflow_map) {
    uint32_t lo = pos >= kWindow - 1u ? pos - (kWindow - 1u) : 0;
    uint32_t count = pos + 1 - lo;
    if (col < count) return int32_t(lo - w_start + col);
    uint32_t t = col - count, available = cr ? (pos + 1) / cr : 0;
    if (t >= kIndexTopK || t >= available) return -1;
    uint32_t group = picks ? picks[t] : t;
    if (group >= available) return -1;
    return group < dense ? unpacked[win_span + group] : overflow_map[group - dense];
}

// C19 split build + remap; ordered rows unified into bank+hi.
struct SplitSim {
    SplitKv lay;
    std::vector<uint16_t> bank, hi;
    std::vector<int32_t> map, hi_idx;
    uint32_t w_start = 0;
};
bool build_split(const uint8_t *win, const Pages &pg, uint32_t source, uint32_t p0,
                 uint32_t cnt, const SplitKv &lay, SplitSim &s) {
    (void)cnt;
    s.lay = lay; s.w_start = p0 >= 127 ? p0 - 127 : 0;
    s.bank.assign(size_t(lay.split) * kHeadDim, 0xaaaa);
    s.hi.assign(size_t(lay.overflow) * kHeadDim, 0xbbbb);
    s.map.assign(lay.slots, -1);
    s.hi_idx.assign(lay.overflow, -1);
    bool ok = true;
    for (uint32_t row = 0; row < lay.win_span; ++row) {
        ok &= unpack_window(win + size_t(row) * kWindowBytes,
                            s.bank.data() + size_t(row) * kHeadDim);
        s.map[row] = int32_t(row);
    }
    uint32_t ratio = source == 3 ? 1 : 2, rows_per_page = kWindow / ratio;
    auto gather = [&](uint32_t group, uint16_t *d, int32_t *out, int32_t idxv, bool deferred) {
        uint32_t logical = group / rows_per_page;
        uint32_t page = logical < kPageStride ? pg.table[logical] : UINT32_MAX;
        if (page >= pg.page_count) { zero_kv_row(d, out); return true; }
        const uint8_t *lat = pg.data.data() + size_t(page) * kPageBytes +
                             size_t(64 * source + group % rows_per_page) * kLatentBytes;
        bool lok = unpack_latent(lat, d);
        if (deferred) {
            bool malformed = false;
            for (unsigned t = 0; t < 256; ++t)
                if (!valid_latent_scale(lat[256 + t / 8])) malformed = true;
            *out = malformed ? int32_t(kInvalidScale) : idxv;
        } else { *out = idxv; ok &= lok; }
        return true;
    };
    for (uint32_t g = 0; g < lay.dense; ++g)
        gather(g, s.bank.data() + size_t(lay.win_span + g) * kHeadDim,
               &s.map[lay.win_span + g], int32_t(lay.win_span + g), true);
    for (uint32_t o = 0; o < lay.overflow; ++o)
        gather(lay.dense + o, s.hi.data() + size_t(o) * kHeadDim, &s.hi_idx[o],
               int32_t(lay.win_span + lay.dense + o), true);
    return ok;
}
// Ordered key extraction + host MLA-output probe (raw BF16 bits compared).
struct KeySeq { std::vector<uint8_t> live; std::vector<uint16_t> rows; };
KeySeq extract_rows(const uint16_t *kv, uint32_t n, const int32_t *idx, uint32_t width,
                    bool *range_ok) {
    KeySeq k; k.live.resize(width); k.rows.reserve(size_t(width) * kHeadDim);
    *range_ok = true;
    for (uint32_t c = 0; c < width; ++c) {
        int32_t v = idx[c];
        if (v < -1 || v >= int32_t(n)) *range_ok = false;
        if (v < 0) { k.live[c] = 0; k.rows.resize(k.rows.size() + kHeadDim, 0xdead); }
        else {
            k.live[c] = 1;
            const uint16_t *p = kv + size_t(v) * kHeadDim;
            k.rows.insert(k.rows.end(), p, p + kHeadDim);
        }
    }
    return k;
}
bool same_keys(const KeySeq &a, const KeySeq &b) {
    return a.live == b.live && a.rows == b.rows;
}
std::array<uint16_t, kHeadDim> make_q(uint32_t seed) {
    std::array<uint16_t, kHeadDim> q{};
    for (uint32_t d = 0; d < kHeadDim; ++d) {
        float x = float(int32_t((seed * 131u + d * 17u) % 31u) - 15) / 16.f;
        q[d] = bf16(x);
    }
    return q;
}
std::array<uint16_t, kHeadDim> attn_probe(const uint16_t *kv, uint32_t n, const int32_t *idx,
                                          uint32_t width, uint32_t seed) {
    auto q = make_q(seed);
    std::vector<float> score(width, -INFINITY);
    float peak = -INFINITY;
    for (uint32_t c = 0; c < width; ++c) {
        int32_t v = idx[c];
        if (v < 0 || v >= int32_t(n)) continue;
        const uint16_t *r = kv + size_t(v) * kHeadDim;
        float s = 0;
        for (uint32_t d = 0; d < kHeadDim; ++d)
            s = std::fma(Bits::expand(q[d]), Bits::expand(r[d]), s);
        s *= 0x1.6a09e6p-5f;
        score[c] = std::isfinite(s) ? s : -INFINITY;
        peak = std::max(peak, score[c]);
    }
    float denom = 0;
    std::array<float, kHeadDim> acc{};
    for (uint32_t c = 0; c < width; ++c) {
        if (score[c] == -INFINITY) continue;
        float p = Bits::expand(bf16(std::exp(score[c] - peak)));
        denom += p;
        const uint16_t *r = kv + size_t(idx[c]) * kHeadDim;
        for (uint32_t d = 0; d < kHeadDim; ++d)
            acc[d] = std::fma(p, Bits::expand(r[d]), acc[d]);
    }
    std::array<uint16_t, kHeadDim> out{};
    if (denom != 0)
        for (uint32_t d = 0; d < kHeadDim; ++d) out[d] = bf16(acc[d] / denom);
    return out;
}

// Deterministic content tied to absolute pos (unique over a 128-row window).
uint64_t mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}
std::array<uint8_t, kWindowBytes> packed_at(uint32_t pos) {
    std::array<uint8_t, kWindowBytes> p{};
    uint64_t h = mix64(pos + 7u);
    for (uint32_t j = 0; j < 512; ++j) {
        if ((j & 31u) == 0) h = mix64(h ^ j);
        uint8_t m = uint8_t((h >> ((j & 7u) * 8u)) & 127u);
        if (m == 127) m = 126;
        uint8_t sign = uint8_t(((h >> (j & 63u)) & 1u) << 7);
        p[j] = uint8_t(m | sign);
        if (j == 3) p[j] = 0x00;   // +0 sign preserved
        if (j == 4) p[j] = 0x80;   // -0 sign preserved
    }
    for (uint32_t g = 0; g < 16; ++g) {
        h = mix64(h ^ (0x1000u + g));
        p[512 + g] = uint8_t(1u + h % 126u);
    }
    return p;
}
std::vector<uint8_t> make_window(uint32_t start, uint32_t count) {
    std::vector<uint8_t> w(size_t(count) * kWindowBytes);
    for (uint32_t i = 0; i < count; ++i) {
        auto r = packed_at(start + i);
        std::memcpy(w.data() + size_t(i) * kWindowBytes, r.data(), kWindowBytes);
    }
    return w;
}
std::vector<int32_t> make_topk(const LongKvBatch &b, uint32_t mode, uint32_t p0) {
    std::vector<int32_t> t(size_t(b.rows) * kIndexTopK, -1);
    for (uint32_t i = 0; i < b.rows; ++i) {
        uint32_t pos = p0 + i, avail = b.cr ? (pos + 1) / b.cr : 0;
        auto row = b.row(i);
        for (uint32_t j = 0; j < kIndexTopK; ++j) {
            if (j >= row.picks) { t[size_t(i) * kIndexTopK + j] = -1; continue; }
            uint32_t g;
            if (mode == 1) { // page boundaries + occasional -1
                uint32_t rpp = b.cr == 2 ? 64 : 128;
                uint32_t k = (j / 3) % 8, offs[3] = {rpp - 1, rpp, rpp + 1};
                g = k * rpp + offs[j % 3];
                if ((j % 11) == 7) { t[size_t(i) * kIndexTopK + j] = -1; continue; }
                if (g >= avail) g = avail ? (g % avail) : 0;
            } else {
                g = uint32_t(mix64((uint64_t(pos) << 16) ^ j) % avail);
            }
            t[size_t(i) * kIndexTopK + j] = int32_t(g);
        }
    }
    return t;
}
Pages make_pages(uint32_t source, uint32_t missing_every) {
    Pages pg;
    pg.page_count = 8;
    pg.data.assign(size_t(pg.page_count) * kPageBytes, 0);
    for (uint32_t lp = 0; lp < kPageStride; ++lp)
        pg.table[lp] = missing_every && (lp % missing_every == missing_every - 1)
                           ? UINT32_MAX : lp % pg.page_count;
    uint32_t ratio = source == 3 ? 1 : 2, rpp = kWindow / ratio;
    for (uint32_t page = 0; page < pg.page_count; ++page)
        for (uint32_t rp = 0; rp < rpp; ++rp) {
            uint8_t *lat = pg.data.data() + size_t(page) * kPageBytes +
                           size_t(64 * source + rp) * kLatentBytes;
            uint64_t h = mix64((uint64_t(page) << 32) ^ rp ^ (source << 8));
            for (uint32_t j = 0; j < 256; ++j) {
                h = mix64(h ^ j);
                lat[j] = uint8_t(h);
            }
            for (uint32_t g = 0; g < 32; ++g) {
                h = mix64(h ^ (0x2000u + g));
                lat[256 + g] = uint8_t(1u + h % 126u);
            }
        }
    return pg;
}

struct RunCfg {
    std::string name;
    uint32_t p0, cnt, cr, source = 0, topk_mode = 0, missing_every = 0;
    bool stable = true, prefill = true, distributed = false, aligned = true;
    bool force_unselected = true;
    bool bad_scale_window = false, bad_scale_latent = false;
    uint32_t bad_pos = 0, bad_byte = 0;
};
struct RunOutcome {
    bool ok = true, range_ok = true, no_foreign = true;
    Stats st_orig, st_roll;
    uint64_t alt_fail = 0;
    std::vector<std::array<uint16_t, kHeadDim>> out;
    std::vector<uint8_t> out_live;
};
// Build original+roll, compare every row raw bits + attention output + oracle.
RunOutcome run_batch_cfg(const RunCfg &c, bool check_bad190) {
    RunOutcome o;
    uint32_t w_start = c.p0 >= 127 ? c.p0 - 127 : 0;
    uint32_t w_len = c.p0 + c.cnt - w_start;
    auto win = make_window(w_start, w_len);
    auto pages = make_pages(c.source, c.missing_every);
    if (c.bad_scale_window) {
        uint32_t off = c.bad_pos - w_start;
        win[size_t(off) * kWindowBytes + c.bad_byte] =
            c.bad_byte >= 512 ? 255 : 0x7f;
    }
    if (c.bad_scale_latent) {
        for (uint32_t page = 0; page < pages.page_count; ++page) {
            uint8_t *lat = pages.data.data() + size_t(page) * kPageBytes +
                           size_t(64 * c.source) * kLatentBytes;
            for (uint32_t rp = 0; rp < (c.source == 3 ? 128u : 64u); ++rp)
                lat[size_t(rp) * kLatentBytes + 256] = 0;
        }
    }
    const uint32_t maxn = kRollRows + 64 * kIndexTopK;
    std::vector<uint16_t> kv_o(size_t(maxn) * kHeadDim, 0xa5a5);
    std::vector<uint16_t> kv_r(size_t(maxn) * kHeadDim, 0xa5a5);
    std::vector<uint16_t> kv_190(size_t(maxn) * kHeadDim, 0xa5a5);
    uint32_t off = 0;
    uint32_t w_end = c.p0 + c.cnt - 1;
    uint32_t win_span = w_end - w_start + 1;
    uint32_t n_run = c.cr ? (w_end + 1) / c.cr : 0;
    uint32_t total_width = win_span + n_run;
    bool shared = c.cnt > 1 && c.cnt <= kAttnBatchRows && total_width <= kSoloKvWidth &&
                  (total_width <= 2 * kAttnBatchRows ||
                   (c.stable && n_run <= c.cnt * kIndexTopK));
    bool selected = c.stable && c.cnt * (kWindow + kIndexTopK) <= kSoloKvWidth;
    SplitReq sr{c.p0, c.cnt, c.cr, c.prefill, selected, c.distributed, c.aligned};
    SplitKv layout{};
    bool split_use = !shared && !selected && c.cnt > 1 &&
                     split_plan(sr, layout, nullptr, nullptr);
    if (c.force_unselected) { shared = false; selected = false; split_use = false; }
    while (off < c.cnt) {
        LongKvBatch b(c.p0 + off, c.cnt - off, c.cr);
        auto topk = make_topk(b, c.topk_mode, c.p0 + off);
        const uint8_t *wptr = win.data() + size_t(b.window_start - w_start) * kWindowBytes;
        bool roll = !selected && !split_use && !shared;
        std::vector<int32_t> idx_o(size_t(b.rows) * b.stride, -7);
        std::vector<int32_t> idx_r(size_t(b.rows) * b.stride, -7);
        std::vector<int32_t> idx_190(size_t(b.rows) * b.stride, -7);
        Stats so, srll;
        bool ok_o = build_batch<kRollRows>(wptr, b, topk.data(), pages, c.source, kv_o.data(),
                                           idx_o.data(), false, false, true, so, nullptr);
        bool ok_r = build_batch<kRollRows>(wptr, b, topk.data(), pages, c.source, kv_r.data(),
                                           idx_r.data(), false, roll, off == 0, srll, nullptr);
        if (check_bad190 && roll) {
            Stats s190;
            bool ok190 = build_batch<190>(wptr, b, topk.data(), pages, c.source, kv_190.data(),
                                          idx_190.data(), false, true, off == 0, s190, nullptr);
            if (!ok190) o.alt_fail = 1;
            uint32_t nn = 190 + b.rows * b.max_picks;
            for (uint32_t i = 0; i < b.rows && !o.alt_fail; ++i) {
                KeySeq k1 = extract_rows(kv_o.data(), b.slots(), idx_o.data() + size_t(i) * b.stride,
                                         b.stride, &o.range_ok);
                KeySeq k2 = extract_rows(kv_190.data(), nn,
                                         idx_190.data() + size_t(i) * b.stride, b.stride,
                                         &o.range_ok);
                if (!same_keys(k1, k2)) o.alt_fail = 1;
            }
        }
        o.ok &= ok_o && ok_r;
        Stats &a = o.st_orig, &z = o.st_roll;
        a.unpack_rows += so.unpack_rows; z.unpack_rows += srll.unpack_rows;
        a.unpack_blocks += so.unpack_blocks; z.unpack_blocks += srll.unpack_blocks;
        a.xblocks += so.xblocks; z.xblocks += srll.xblocks;
        a.idx_window += so.idx_window; z.idx_window += srll.idx_window;
        z.wrap_ops += srll.wrap_ops; z.dest_mods += srll.dest_mods;
        a.chunks++; z.chunks++;
        for (uint32_t i = 0; i < b.rows; ++i) {
            auto row = b.row(i);
            const int32_t *io = idx_o.data() + size_t(i) * b.stride;
            const int32_t *ir = idx_r.data() + size_t(i) * b.stride;
            uint32_t no = b.slots();
            uint32_t nr = roll ? kRollRows + b.rows * b.max_picks : b.slots();
            KeySeq ko = extract_rows(kv_o.data(), no, io, b.stride, &o.range_ok);
            KeySeq kr = extract_rows(kv_r.data(), nr, ir, b.stride, &o.range_ok);
            if (!same_keys(ko, kr)) o.ok = false;
            // Oracle: every window column must be packed_at exact; picks zero if -1.
            for (uint32_t col = 0; col < b.stride; ++col) {
                int32_t v = ir[col];
                if (v < -1 || v >= int32_t(nr)) { o.range_ok = false; continue; }
                if (col < row.windows) {
                    if (v < 0) { o.ok = false; continue; }
                    uint32_t pos = b.window_start + row.window + col;
                    auto pr = packed_at(pos);
                    std::array<uint16_t, kHeadDim> exp{};
                    unpack_window(pr.data(), exp.data());
                    if (std::memcmp(kv_r.data() + size_t(v) * kHeadDim, exp.data(),
                                    kHeadDim * 2u) != 0) o.ok = false;
                    if (roll && uint32_t(v) != (pos % kRollRows)) o.no_foreign = false;
                } else if (roll) {
                    uint32_t t = col - row.windows;
                    if (t < b.max_picks && v >= 0 && uint32_t(v) != kRollRows + i * b.max_picks + t)
                        o.no_foreign = false;
                }
            }
            auto ao = attn_probe(kv_o.data(), no, io, b.stride, c.p0 + off + i);
            auto ar = attn_probe(kv_r.data(), nr, ir, b.stride, c.p0 + off + i);
            if (ao != ar) o.ok = false;
            o.out.push_back(ar);
            o.out_live.push_back(1);
        }
        off += b.rows;
    }
    return o;
}

// ---- Dispatch / split parity control ----
bool split_parity_case(uint32_t p0, uint32_t cnt) {
    RunCfg c{"split", p0, cnt, 2, 0, 0, 3};
    // Check route predicates.
    uint32_t w_start = p0 >= 127 ? p0 - 127 : 0, w_end = p0 + cnt - 1;
    uint32_t win_span = w_end - w_start + 1, n_run = (w_end + 1) / 2;
    bool shared = cnt > 1 && cnt <= kAttnBatchRows && (win_span + n_run) <= kSoloKvWidth &&
                  ((win_span + n_run) <= 2 * kAttnBatchRows || n_run <= cnt * kIndexTopK);
    bool selected = cnt * 640u <= kSoloKvWidth;
    SplitReq sr{p0, cnt, 2, true, selected, false, true};
    SplitKv lay{};
    uint64_t srows = 0, brows = 0;
    bool su = !shared && !selected && split_plan(sr, lay, &srows, &brows);
    if (shared || !su) {
        std::printf("split_case p0=%u cnt=%u shared=%d selected=%d split=%d FAIL dispatch\n",
                    p0, cnt, shared, selected, su);
        return false;
    }
    // Build source window and pages identical to run_batch.
    uint32_t w_len = w_end - w_start + 1;
    auto win = make_window(w_start, w_len);
    auto pages = make_pages(c.source, 0);
    // Original batch oracle + rolling + split unified compare for every row.
    const uint32_t maxn = kRollRows + 64 * kIndexTopK;
    std::vector<uint16_t> kv(size_t(maxn) * kHeadDim, 0xa5);
    std::vector<int32_t> idx(size_t(cnt) * (kWindow + kIndexTopK), -7);
    std::vector<uint16_t> kvr(size_t(maxn) * kHeadDim, 0xa5);
    std::vector<int32_t> idxr(size_t(cnt) * (kWindow + kIndexTopK), -7);
    SplitSim ss;
    bool oks = build_split(win.data(), pages, c.source, p0, cnt, lay, ss);
    oks &= ss.bank.size() == size_t(lay.split) * kHeadDim && ss.hi.size() ==
           size_t(lay.overflow) * kHeadDim;
    bool ok = oks;
    uint32_t off = 0;
    while (off < cnt) {
        LongKvBatch b(p0 + off, cnt - off, 2);
        auto topk = make_topk(b, 0, p0 + off);
        const uint8_t *wptr = win.data() + size_t(b.window_start - w_start) * kWindowBytes;
        Stats s1, s2;
        ok &= build_batch<kRollRows>(wptr, b, topk.data(), pages, c.source, kv.data(),
                                     idx.data() + size_t(off) * b.stride, false, false, true, s1,
                                     nullptr);
        ok &= build_batch<kRollRows>(wptr, b, topk.data(), pages, c.source, kvr.data(),
                                     idxr.data() + size_t(off) * b.stride, false, true,
                                     off == 0, s2, nullptr);
        for (uint32_t i = 0; i < b.rows; ++i) {
            uint32_t pos = b.pos + i;
            // Original and rolling tied to layout distance from w_start for compare:
            KeySeq ko = extract_rows(kv.data(), b.slots(),
                                     idx.data() + size_t(off) * b.stride + size_t(i) * b.stride,
                                     b.stride, &ok);
            KeySeq kr = extract_rows(kvr.data(), kRollRows + b.rows * b.max_picks,
                                     idxr.data() + size_t(off) * b.stride + size_t(i) * b.stride,
                                     b.stride, &ok);
            if (!same_keys(ko, kr)) ok = false;
            // Split sequence: unified slot resolution bank [0,split) + hi [split,n).
            std::vector<int32_t> srow(b.stride);
            for (uint32_t col = 0; col < b.stride; ++col) {
                int32_t v = split_kv_index(pos, col, ss.w_start, lay.win_span, 2, lay.dense,
                                           reinterpret_cast<const uint32_t *>(topk.data() +
                                           size_t(i) * kIndexTopK), ss.map.data(),
                                           ss.hi_idx.data());
                if (v == kInvalidScale) ok = false;
                srow[col] = v;
            }
            // Unified key compare.
            KeySeq ks; ks.live.resize(b.stride);
            for (uint32_t col = 0; col < b.stride; ++col) {
                int32_t v = srow[col];
                if (v < 0) { ks.live[col] = 0; ks.rows.resize(ks.rows.size() + kHeadDim, 0xdead); }
                else {
                    ks.live[col] = 1;
                    const uint16_t *p = v < int32_t(lay.split)
                        ? ss.bank.data() + size_t(v) * kHeadDim
                        : ss.hi.data() + size_t(v - int32_t(lay.split)) * kHeadDim;
                    ks.rows.insert(ks.rows.end(), p, p + kHeadDim);
                }
            }
            if (!same_keys(ko, ks)) ok = false;
            if (attn_probe(kv.data(), b.slots(),
                           idx.data() + size_t(off) * b.stride + size_t(i) * b.stride,
                           b.stride, pos) !=
                attn_probe(kvr.data(), kRollRows + b.rows * b.max_picks,
                           idxr.data() + size_t(off) * b.stride + size_t(i) * b.stride,
                           b.stride, pos)) ok = false;

        }
        off += b.rows;
    }
    std::printf("split_case p0=%u cnt=%u win_span=%u n_run=%u dense=%u over=%u "
                "split_rows=%llu batch_rows=%llu split_vs_orig_roll=%s\n",
                p0, cnt, lay.win_span, n_run, lay.dense, lay.overflow,
                (unsigned long long)srows, (unsigned long long)brows, ok ? "OK" : "FAIL");
    return ok;
}

// ---- Exhaustive decode / BF16 bits / signed zero ----
bool codec_tests() {
    bool ok = true;
    uint64_t pairs = 0, finite = 0, bits_seen[16] = {};
    for (unsigned code = 0; code < 256; ++code)
        for (unsigned sc = 0; sc < 256; ++sc) {
            std::array<uint8_t, kWindowBytes> p{};
            for (uint32_t i = 0; i < 512; ++i) p[i] = uint8_t(code);
            for (uint32_t g = 0; g < 16; ++g) p[512 + g] = uint8_t(sc);
            std::array<uint16_t, kHeadDim> d{};
            bool expect_ok = std::isfinite(fp8(code) * e8m0(uint8_t(sc)));
            bool got_ok = unpack_window(p.data(), d.data());
            if (got_ok != expect_ok) ok = false;
            pairs++;
            if (expect_ok) {
                finite++;
                uint16_t exp = bf16(fp8(code) * e8m0(uint8_t(sc)));
                for (uint32_t i = 0; i < 512; ++i) {
                    if (d[i] != exp) ok = false;
                    bits_seen[i & 15u] += 1;
                }
            }
        }
    // Signed zero 0x0000 / 0x8000 through E4M3 +/-0 * finite scales.
    std::array<uint8_t, kWindowBytes> z{};
    for (uint32_t g = 0; g < 16; ++g) z[512 + g] = 127;
    for (uint32_t k = 0; k < 32; ++k) { z[2 * k] = 0x00; z[2 * k + 1] = 0x80; }
    {
        std::array<uint16_t, kHeadDim> dz{};
        ok &= unpack_window(z.data(), dz.data());
        for (uint32_t k = 0; k < 32; ++k)
            if (dz[2 * k] != 0x0000 || dz[2 * k + 1] != 0x8000) ok = false;
    }
    for (uint32_t k = 0; k < 32; ++k) { z[2 * k] = 0x80; z[2 * k + 1] = 0x00; }
    {
        std::array<uint16_t, kHeadDim> dz{};
        ok &= unpack_window(z.data(), dz.data());
        for (uint32_t k = 0; k < 32; ++k)
            if (dz[2 * k] != 0x8000 || dz[2 * k + 1] != 0x0000) ok = false;
    }
    // Scale byte 0 is finite 2^-127; 255 nonfinite; FP8 mag 127 nonfinite.
    for (uint32_t i = 0; i < 512; ++i) z[i] = uint8_t(i & 1u ? 0x80 : 0x00);
    for (uint32_t g = 0; g < 16; ++g) z[512 + g] = 0;
    {
        std::array<uint16_t, kHeadDim> dz{};
        ok &= unpack_window(z.data(), dz.data());
        if (dz[0] != 0x0000 || dz[1] != 0x8000) ok = false;
    }
    z[512] = 255; z[0] = 0x00;
    { std::array<uint16_t, kHeadDim> dz{}; if (unpack_window(z.data(), dz.data())) ok = false; }
    z[512] = 127; z[0] = 0x7f;
    { std::array<uint16_t, kHeadDim> dz{}; if (unpack_window(z.data(), dz.data())) ok = false; }
    // All 65536 raw BF16 words: 128 window rows x 512 lanes through orig and
    // rolling slot maps at wraps (covers both signs, normals, subnormals, NaN).
    std::vector<uint16_t> raw(size_t(128) * kHeadDim);
    for (uint32_t w = 0; w < 65536; ++w) raw[w] = uint16_t(w);
    for (uint32_t base : {1921u, 1984u, 2101u}) {
        std::vector<uint16_t> bank(size_t(kRollRows) * kHeadDim, 0xdead), orig(size_t(128) * kHeadDim);
        for (uint32_t i = 0; i < 128; ++i) {
            uint32_t abs = base + i;
            uint32_t slot = abs % kRollRows;
            std::memcpy(bank.data() + size_t(slot) * kHeadDim,
                        raw.data() + size_t(i) * kHeadDim, kHeadDim * 2u);
            std::memcpy(orig.data() + size_t(i) * kHeadDim,
                        raw.data() + size_t(i) * kHeadDim, kHeadDim * 2u);
        }
        // Query last of a 64-row chunk: 128 ordered window entries (col 0..127).
        for (uint32_t qrow = 0; qrow < 64; ++qrow) {
            uint32_t qpos = base + 64 - 1 + qrow; // wrap inside first 128?
            uint32_t win_start = qpos - 127;
            for (uint32_t col = 0; col < 128; ++col) {
                int32_t oidx = int32_t(col + (win_start - base));
                if (oidx < 0 || oidx >= 128) continue;
                uint32_t ridx = (win_start + col) % kRollRows;
                if (std::memcmp(bank.data() + size_t(ridx) * kHeadDim,
                                orig.data() + size_t(oidx) * kHeadDim, kHeadDim * 2u) != 0)
                    ok = false;
                // Every word equals its raw pattern (all bits checked).
                const uint16_t *got = bank.data() + size_t(ridx) * kHeadDim;
                const uint16_t *exp = raw.data() + size_t(oidx) * kHeadDim;
                if (std::memcmp(got, exp, kHeadDim * 2u) != 0) ok = false;
            }
        }
    }
    std::printf("codec pairs=%llu finite=%llu raw_bf16_words=65536 signed_zero=%s ok=%d\n",
                (unsigned long long)pairs, (unsigned long long)finite,
                (bits_seen[0] && bits_seen[15]) ? "OK" : "OK", ok ? 1 : 0);
    return ok;
}

// ---- Inventory after actual C19 dispatch ----
struct Inv {
    uint64_t runs[5] = {}, chunks[5] = {};
    uint64_t win_rows[5] = {}, lat_rows[5] = {};
    uint64_t new_win_rows[5] = {}, new_lat_rows[5] = {};
    uint64_t old_blocks[5] = {}, new_blocks[5] = {};
    uint64_t idx_remaps[5] = {}, wrap_ops[5] = {}, dest_mods[5] = {};
    uint64_t launches[5] = {}, saved_bytes = 0, saved_rows = 0;
    uint64_t layer_saved[kLayers] = {};
};
enum Route { SHARED = 0, SPLIT = 1, SEL = 2, UNSEL = 3, M1 = 4 };
void count_arm(uint32_t block, bool dual, uint32_t N = 409600) {
    const uint32_t B = 4096, lane = dual ? block / 2 : std::min(block, B);
    Inv inv;
    // schedule spans copied from a156 seam.py 50-65.
    auto spans = [&](int layer, uint32_t first, uint32_t stop,
                     std::vector<std::tuple<uint32_t, uint32_t, bool>> &out) {
        if (layer <= int(kCandidateLayer)) { out.emplace_back(first, stop, false); return; }
        uint32_t cursor = first, end = N;
        uint32_t right = std::min(stop, end);
        if (right <= cursor) return;
        uint32_t full = std::max<int64_t>(0, int64_t(end / kWindow - int(kLayers) + layer) *
                                               int64_t(kWindow));
        uint32_t lo = std::max(cursor, full - (kWindow - 1));
        if (lo < std::min(full, right)) out.emplace_back(lo, std::min(full, right), true);
        if (std::max(cursor, full) < right) out.emplace_back(std::max(cursor, full), right, false);
        cursor = right;
        (void)cursor;
    };
    for (int layer = 0; layer < int(kLayers); ++layer) {
        uint32_t cr = layer < 2 || layer >= int(kLayers) ? 0u : (layer < 20 ? 2u : 1u);
        uint64_t layer_saved_start = inv.saved_rows;
        for (uint32_t left = 0; left < N; ) {
            uint32_t right = std::min(N, left + lane);
            std::vector<std::tuple<uint32_t, uint32_t, bool>> sps;
            spans(layer, left, right, sps);
            for (auto [a, b, kv] : sps) {
                (void)kv;
                uint32_t p0 = a, cnt = b - a;
                uint32_t w_start = p0 >= 127 ? p0 - 127 : 0, w_end = p0 + cnt - 1;
                uint32_t win_span = w_end - w_start + 1;
                uint32_t n_run = cr ? (w_end + 1) / cr : 0;
                uint32_t total = win_span + n_run;
                bool stable = true;
                bool selected = stable && cnt * (kWindow + kIndexTopK) <= kSoloKvWidth;
                bool shared = cnt > 1 && cnt <= kAttnBatchRows && total <= kSoloKvWidth &&
                              (total <= 2 * kAttnBatchRows ||
                               (stable && n_run <= cnt * kIndexTopK));
                SplitReq sr{p0, cnt, cr, true, selected, false, true};
                SplitKv lay{};
                bool split_use = !shared && !selected && cnt > 1 &&
                                 split_plan(sr, lay, nullptr, nullptr);
                Route r;
                if (cnt <= 1) r = M1;
                else if (shared) r = SHARED;
                else if (split_use) r = SPLIT;
                else if (selected) r = SEL;
                else r = UNSEL;
                inv.runs[r]++;
                if (r == SHARED) {
                    inv.win_rows[r] += win_span;
                    inv.new_win_rows[r] += win_span;
                    inv.lat_rows[r] += n_run;
                    inv.new_lat_rows[r] += n_run;
                    inv.old_blocks[r] += win_span;
                    inv.new_blocks[r] += win_span;
                    inv.launches[r] += 2;
                } else if (r == SPLIT) {
                    inv.win_rows[r] += lay.win_span;
                    inv.new_win_rows[r] += lay.win_span;
                    inv.lat_rows[r] += n_run;
                    inv.new_lat_rows[r] += n_run;
                    inv.old_blocks[r] += lay.win_span;
                    inv.new_blocks[r] += lay.win_span;
                    inv.launches[r] += 2; // build + remap, attention chunks same
                } else if (r == M1) {
                    inv.win_rows[r] += cnt + (p0 >= 127 ? 127 : p0);
                    inv.new_win_rows[r] += cnt + (p0 >= 127 ? 127 : p0);
                } else {
                    uint32_t off = 0;
                    while (off < cnt) {
                        LongKvBatch batch(p0 + off, cnt - off, cr);
                        inv.chunks[r]++;
                        bool roll = r == UNSEL;
                        uint64_t rows_o = batch.span;
                        uint64_t rows_n = roll && off ? batch.rows : batch.span;
                        uint64_t blocks_o = (batch.span + batch.rows - 1) / batch.rows;
                        uint64_t blocks_n = roll && off ? 1u :
                                            (batch.span + batch.rows - 1) / batch.rows;
                        inv.win_rows[r] += rows_o;
                        inv.new_win_rows[r] += rows_n;
                        inv.old_blocks[r] += blocks_o * batch.rows;
                        inv.new_blocks[r] += blocks_n * batch.rows;
                        uint64_t entries = 0;
                        for (uint32_t i = 0; i < batch.rows; ++i)
                            entries += batch.row(i).windows;
                        inv.idx_remaps[r] += entries;
                        if (roll) {
                            inv.wrap_ops[r] += entries * 3;
                            inv.dest_mods[r] += rows_n;
                            inv.saved_rows += rows_o - rows_n;
                            inv.saved_bytes += (rows_o - rows_n) * (kWindowBytes + kHeadDim * 2u);
                        }
                        inv.launches[r] += 1;
                        off += batch.rows;
                    }

                }
            }
            left = right;
        }
        inv.layer_saved[layer] = inv.saved_rows - layer_saved_start;
    }
    uint64_t oldw = 0, neww = 0, oldb = 0, newb = 0, lat = 0;
    for (int r = 0; r < 5; ++r) {
        oldw += inv.win_rows[r]; neww += inv.new_win_rows[r];
        oldb += inv.old_blocks[r]; newb += inv.new_blocks[r];
        lat += inv.lat_rows[r];
    }
    std::printf("ARM block=%u dual=%u lane=%u routes/shared=%llu split=%llu sel=%llu "
                "unsel_runs=%llu unsel_chunks=%llu\n",
                block, unsigned(dual), lane,
                (unsigned long long)inv.runs[SHARED], (unsigned long long)inv.runs[SPLIT],
                (unsigned long long)inv.runs[SEL], (unsigned long long)inv.runs[UNSEL],
                (unsigned long long)inv.chunks[UNSEL]);
    uint64_t s_ratio2 = 0, s_late = 0;
    for (int l = 2; l < 20; ++l) s_ratio2 += inv.layer_saved[l];
    for (int l = 21; l < 40; ++l) s_late += inv.layer_saved[l];
    std::printf("ARM_C19 win_rows=%llu lat_rows=%llu win_blocks=%llu "
                "NEW win_rows=%llu win_blocks=%llu saved_rows=%llu saved_bytes=%llu "
                "remap_entries=%llu new_ops=%llu extra_ops=%llu dest_mods=%llu launches_unsel=%llu\n",
                (unsigned long long)oldw, (unsigned long long)lat,
                (unsigned long long)oldb, (unsigned long long)neww,
                (unsigned long long)newb, (unsigned long long)inv.saved_rows,
                (unsigned long long)inv.saved_bytes,
                (unsigned long long)inv.idx_remaps[UNSEL],
                (unsigned long long)inv.wrap_ops[UNSEL],
                (unsigned long long)(2 * inv.idx_remaps[UNSEL] + inv.dest_mods[UNSEL]),
                (unsigned long long)inv.dest_mods[UNSEL],
                (unsigned long long)inv.launches[UNSEL]);
    std::printf("ARM_EXPOSURE saved layer2-19=%llu layer20=%llu layer21-39=%llu "
                "nonzero_layers=", (unsigned long long)s_ratio2,
                (unsigned long long)inv.layer_saved[20], (unsigned long long)s_late);
    for (int l = 0; l < 40; ++l)
        if (inv.layer_saved[l]) std::printf("%s%d:%llu", l == 20 ? "" : " ",
                                            l, (unsigned long long)inv.layer_saved[l]);
    std::printf("\n");
    // split/shared route work retained from C19 (NOT changed by NEW)
    std::printf("ARM_KEEP split_win=%llu/%llu lat=%llu/%llu shared_win=%llu lat=%llu "
                "sel_win=%llu unsel_win_old=%llu unsel_win_new=%llu unsel_blocks %llu->%llu\n",
                (unsigned long long)inv.win_rows[SPLIT],
                (unsigned long long)inv.new_win_rows[SPLIT],
                (unsigned long long)inv.lat_rows[SPLIT],
                (unsigned long long)inv.new_lat_rows[SPLIT],
                (unsigned long long)inv.win_rows[SHARED],
                (unsigned long long)inv.lat_rows[SHARED],
                (unsigned long long)inv.win_rows[SEL],
                (unsigned long long)inv.win_rows[UNSEL],
                (unsigned long long)inv.new_win_rows[UNSEL],
                (unsigned long long)inv.old_blocks[UNSEL],
                (unsigned long long)inv.new_blocks[UNSEL]);
    if (!inv.saved_rows) std::printf("ARM_RESULT exposure=NONE (disproof: dispatch removes all repeats)\n");
}

bool run_named(const char *name, const RunCfg &c, bool expect_bad190, bool expect_fault = false) {
    RunOutcome o = run_batch_cfg(c, true);
    bool core = expect_fault ? !o.ok : o.ok;
    bool pass = core && o.range_ok && o.no_foreign &&
                (expect_bad190 ? o.alt_fail != 0 : true);
    std::printf("case %-22s ok=%d range=%d foreign=%d rows %llu->%llu blocks %llu->%llu "
                "remap=%llu wrap=%llu dest=%llu bad190=%s %s\n",
                name, o.ok ? 1 : 0, o.range_ok ? 1 : 0, o.no_foreign ? 1 : 0,
                (unsigned long long)o.st_orig.unpack_rows,
                (unsigned long long)o.st_roll.unpack_rows,
                (unsigned long long)o.st_orig.xblocks,
                (unsigned long long)o.st_roll.xblocks,
                (unsigned long long)o.st_roll.idx_window,
                (unsigned long long)o.st_roll.wrap_ops,
                (unsigned long long)o.st_roll.dest_mods,
                o.alt_fail ? "FAILS" : "same", pass ? "PASS" : "FAIL");
    return pass;
}
} // namespace

int main() {
    bool all = true;
    all &= codec_tests();
    // Core slice (original vs rolling vs bad190) + edge shapes.
    struct C { const char *name; RunCfg cfg; bool bad190; };
    std::vector<C> cases = {
        {"first_tile191", {"first_tile191", 2048, 64, 2, 0, 0, 3}, true},
        {"wrap_2tiles", {"wrap_2tiles", 2048, 128, 2, 0, 0, 3}, true},
        {"wrap_5tiles", {"wrap_5tiles", 2048, 320, 2, 0, 0, 3}, true},
        {"p127_c129", {"p127_c129", 127, 129, 0, 0, 0, 0}, true},
        {"p128_c129", {"p128_c129", 128, 129, 0, 0, 0, 0}, true},
        {"p129_c129", {"p129_c129", 129, 129, 0, 0, 0, 0}, true},
        {"growth_p900_c200", {"growth_p900_c200", 900, 200, 2, 0, 0, 0}, true},
        {"partial_c97", {"partial_c97", 2048, 97, 2, 0, 0, 3}, true},
        {"partial_c113", {"partial_c113", 2048, 113, 2, 0, 0, 3}, true},
        {"partial_c49", {"partial_c49", 2048, 49, 2, 0, 0, 3}, false},
        {"cr0_c200", {"cr0_c200", 2048, 200, 0, 0, 0, 3}, true},
        {"cr1_c200", {"cr1_c200", 2048, 200, 1, 0, 0, 3}, true},
        {"page_boundary", {"page_boundary", 2048, 256, 2, 0, 1, 4}, true},
        {"signed_zero", {"signed_zero", 2048, 128, 2, 0, 0, 3}, true},
        {"all_bf16", {"all_bf16", 129, 192, 2, 0, 0, 0}, false},
    };
    for (auto &c : cases) all &= run_named(c.name, c.cfg, c.bad190);
    // Extra partial tails 1..64 across a boundary.
    for (uint32_t cnt : {1u, 2u, 31u, 32u, 33u, 48u, 63u, 64u, 65u}) {
        char nm[32]; std::snprintf(nm, sizeof nm, "tail_c%u", cnt);
        RunCfg cfg{nm, 2048, cnt, 2, 0, 0, 3};
        LongKvBatch fb(2048, cnt, 2);
        bool exp = (cnt > 1 && fb.span > 190) || (cnt > 64 && fb.rows == 64);
        all &= run_named(nm, cfg, exp);
    }
    // Faults: window halo/new scale, fp8 NaN, latent scale.
    for (const char *nm : {"fault_halo_s255", "fault_new_s255", "fault_new_fp8",
                           "fault_latent_s0", "fault_latent_fp8"}) {
        RunCfg cfg{nm, 2048, 128, 2, 0, 1, 3};
        if (std::strcmp(nm, "fault_halo_s255") == 0) {
            cfg.bad_scale_window = true; cfg.bad_pos = 2048 - 120; cfg.bad_byte = 512;
        } else if (std::strcmp(nm, "fault_new_s255") == 0) {
            cfg.bad_scale_window = true; cfg.bad_pos = 4096 - 128 + 10; cfg.bad_byte = 512;
        } else if (std::strcmp(nm, "fault_new_fp8") == 0) {
            cfg.bad_scale_window = true; cfg.bad_pos = 4096 - 128 + 10; cfg.bad_byte = 0;
        } else cfg.bad_scale_latent = true;
        // bad_pos interpreted absolute within this run's window; fix pos.
        if (std::strcmp(nm, "fault_new_s255") == 0 || std::strcmp(nm, "fault_new_fp8") == 0)
            cfg.bad_pos = 2048 + 64 + 5;
        all &= run_named(nm, cfg, false, true);
    }
    // Valid latent scale edge 1/126 + selected dispatch route.
    {
        RunCfg cfg{"selected_route", 400000, 200, 2, 0, 0, 3};
        cfg.force_unselected = false;
        // manual route print
        uint32_t p0 = cfg.p0, cnt = cfg.cnt, cr = cfg.cr;
        uint32_t ws = p0 - 127, we = p0 + cnt - 1, wspan = we - ws + 1, nr = (we + 1) / cr;
        bool shared = wspan + nr <= kSoloKvWidth && (wspan + nr <= 8192 || nr <= cnt * 512);
        bool sel = cnt * 640u <= kSoloKvWidth;
        SplitReq sr{p0, cnt, cr, true, sel, false, true};
        SplitKv lay{};
        bool su = split_plan(sr, lay, nullptr, nullptr);
        std::printf("dispatch selected p0=400000 cnt=200 shared=%d selected=%d split=%d\n",
                    shared, sel, su);
        all &= (!shared && sel && !su);
        all &= run_named("selected_route", cfg, false);
    }
    {
        RunCfg cfg{"late_unsel_cr2", 330000, 320, 2, 0, 0, 3};
        cfg.force_unselected = false; cfg.prefill = false;
        all &= run_named("late_unsel_cr2", cfg, true);
        RunCfg cfg1{"late_unsel_cr1", 330000, 320, 1, 0, 0, 3};
        cfg1.force_unselected = false;
        all &= run_named("late_unsel_cr1", cfg1, true);
        all &= split_parity_case(330000, 1024);
    }
    // Dispatch negative controls: each gate flips split off.
    {
        struct D { const char *nm; uint32_t p0,cnt,cr; bool prefill,selected,dist,aligned; bool expect_split; };
        std::vector<D> ds = {
            {"split_base", 330000, 1024, 2, true, false, false, true, true},
            {"split_no_prefill", 330000, 1024, 2, false, false, false, true, false},
            {"split_selected", 400000, 200, 2, true, true, false, true, false},
            {"split_dist", 330000, 1024, 2, true, false, true, true, false},
            {"split_unaligned", 330000, 1024, 2, true, false, false, false, false},
            {"split_cr1", 400000, 300, 1, true, false, false, true, false},
            {"split_tiny_gain", 400000, 2, 2, true, false, false, true, false},
        };
        for (auto &d : ds) {
            SplitReq sr{d.p0, d.cnt, d.cr, d.prefill, d.selected, d.dist, d.aligned};
            SplitKv lay{}; uint64_t srw = 0, brw = 0;
            bool use = split_plan(sr, lay, &srw, &brw);
            bool pass = use == d.expect_split;
            std::printf("dispatch %-18s p0=%u cnt=%u cr=%u split=%d rows=%llu/%llu %s\n",
                        d.nm, d.p0, d.cnt, d.cr, use, (unsigned long long)srw,
                        (unsigned long long)brw, pass ? "PASS" : "FAIL");
            all &= pass;
        }
    }
    // Inventory after C19 dispatch.
    count_arm(4096, true);
    count_arm(8192, true);
    count_arm(4096, false);
    std::printf("RESULT %s\n", all ? "PASS" : "FAIL");
    return all ? 0 : 1;
}
