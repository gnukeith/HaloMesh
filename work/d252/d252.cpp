// D252: downstream CPU source-derived consumer for the actual C20 rolling
// prefill producer, against the next actual cache read, continuation state and
// page writes. Host-only source mirror; no HIP, no target, no weights.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace {

constexpr uint32_t kHeadDim = 512;
constexpr uint32_t kWindow = 128;
constexpr uint32_t kWindowBytes = 528;
constexpr uint32_t kIndexTopK = 512;
constexpr uint32_t kAttnBatchRows = 4096;
constexpr uint32_t kSoloKvWidth = 164000;
constexpr uint32_t kAttnLongRowBatch = 64;
constexpr uint32_t kRollKvRows = kWindow + kAttnLongRowBatch - 1; // 191
constexpr uint32_t kPageStride = 8192;
constexpr uint32_t kPageBytes = 113920;
constexpr uint32_t kLatentBytes = 288;
constexpr uint32_t kKeyBytes = 68;
constexpr uint32_t kPageKeyOffset = 92160;
constexpr uint32_t kPageCount = 37701;
constexpr uint32_t kSource20 = 3;
constexpr uint32_t kTmpBf16Bytes = 64u << 20;
constexpr int32_t kInvalidScale = -2;

struct Bits {
    static uint32_t f2u(float x) { return std::bit_cast<uint32_t>(x); }
    static float u2f(uint32_t u) { return std::bit_cast<float>(u); }
    static float expand(uint16_t b) { return u2f(uint32_t(b) << 16); }
};

// ---- Exact source-mirror arithmetic (pinned C20 hip/formats.hpp, cache.hip,
// runtime_ops.hip) ----
uint16_t bf16_src(float f) {
    uint32_t u = Bits::f2u(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0;
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
float e8m0_src(uint8_t s) {
    if (s == 255) return Bits::u2f(0x7fc00000u);
    return Bits::u2f(s ? uint32_t(s) << 23 : 0x00400000u);
}
float fp8_src(unsigned u) {
    unsigned m = u & 127u;
    unsigned mag = m < 8u ? Bits::f2u(float(m) * 0x1p-9f) : (m + 960u) << 20;
    if (m == 127u) mag = 0x7fc00000u;
    return Bits::u2f(mag | ((u & 128u) << 24));
}
float fp4_src(unsigned u) {
    unsigned m = u & 7u;
    unsigned mag = m < 2u ? m * 0x3f000000u : (252u + m) << 22;
    return Bits::u2f(mag | ((u & 8u) << 28));
}
bool valid_latent_scale(uint32_t code) { return code > 0 && code < 127; }
uint8_t ceil_scale_src(float x) {
    return uint8_t((Bits::f2u(x) + 0x7fffffu) >> 23);
}
uint8_t encode8_src(float x) {
    unsigned u = Bits::f2u(x), m = u & 0x7fffffffu;
    unsigned v = m < 0x3c800000u
                     ? Bits::f2u(Bits::u2f(m) + 0x1p14f) - Bits::f2u(0x1p14f)
                     : ((m + 0x7ffffu + ((m >> 20) & 1u)) >> 20) - 960u;
    return uint8_t(((u >> 24) & 128u) | (v > 126u ? 126u : v));
}
uint8_t encode4_src(float x) {
    float a = std::fabs(x);
    unsigned v = (a > .25f) + (a >= .75f) + (a > 1.25f) + (a >= 1.75f) +
                 (a > 2.5f) + (a >= 3.5f) + (a > 5.0f);
    return uint8_t(((Bits::f2u(x) >> 28) & 8u) | v);
}

bool unpack_window_src(const uint8_t *s, uint16_t *d) {
    bool ok = true;
    for (unsigned t = 0; t < 256; ++t) {
        const float sc = e8m0_src(s[512u + t / 16u]);
        const float x = fp8_src(s[2u * t]) * sc;
        const float y = fp8_src(s[2u * t + 1u]) * sc;
        if (!std::isfinite(x) || !std::isfinite(y)) ok = false;
        d[2u * t] = bf16_src(x);
        d[2u * t + 1u] = bf16_src(y);
    }
    return ok;
}
bool unpack_latent_src(const uint8_t *lat, uint16_t *d) {
    bool ok = true;
    for (unsigned t = 0; t < 256; ++t) {
        uint8_t byte = lat[t];
        unsigned code = lat[256u + t / 8u];
        if (!valid_latent_scale(code)) {
            ok = false;
            d[2 * t] = d[2 * t + 1] = 0x7fc0;
            continue;
        }
        float sc = fp8_src(code);
        d[2u * t] = bf16_src(fp4_src(byte & 15u) * sc);
        d[2u * t + 1u] = bf16_src(fp4_src(byte >> 4) * sc);
    }
    return ok;
}
void zero_kv_row(uint16_t *d) { std::memset(d, 0, kHeadDim * sizeof(uint16_t)); }

// ---- Independent scalar reference tables (LUTs built from separate
// arithmetic; used by the oracle, never by the producer mirror) ----
float ref_e4m3(unsigned u) {
    unsigned m = u & 127u;
    if (m == 127u) return Bits::u2f(0x7fc00000u);
    float v;
    if (m == 0) {
        v = 0.0f;
    } else if (m < 8) {
        v = std::ldexp(float(m), -9);
    } else {
        unsigned e = m >> 3, frac = m & 7u;
        v = std::ldexp(1.f + float(frac) / 8.f, int(e) - 7);
    }
    return (u & 128u) ? -v : v;
}
float ref_e2m1(unsigned u) {
    static constexpr float mag[8] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    float v = mag[u & 7u];
    return (u & 8u) ? -v : v;
}
float ref_e8m0(unsigned s) {
    if (s == 255u) return Bits::u2f(0x7fc00000u);
    if (s == 0u) return std::ldexp(1.f, -127);
    return std::ldexp(1.f, int(s) - 127);
}
uint16_t ref_bf16(float f) {
    uint32_t u = Bits::f2u(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0;
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
struct RefTables {
    uint16_t win[256][256]{};
    uint8_t win_ok[256][256]{};
    uint16_t lat[256][16]{};
    uint8_t lat_ok[256]{};
    RefTables() {
        for (unsigned s = 0; s < 256; ++s) {
            float sc = ref_e8m0(s);
            for (unsigned u = 0; u < 256; ++u) {
                float p = ref_e4m3(u) * sc;
                win_ok[s][u] = uint8_t(std::isfinite(p) ? 1 : 0);
                win[s][u] = ref_bf16(p);
            }
        }
        for (unsigned code = 0; code < 256; ++code) {
            lat_ok[code] = uint8_t(valid_latent_scale(code) ? 1 : 0);
            for (unsigned n = 0; n < 16; ++n) {
                lat[code][n] =
                    lat_ok[code] ? ref_bf16(ref_e2m1(n) * ref_e4m3(code)) : 0x7fc0;
            }
        }
    }
};
const RefTables &ref() {
    static const RefTables t;
    return t;
}
bool unpack_window_ref(const uint8_t *s, uint16_t *d) {
    bool ok = true;
    const auto &t = ref();
    for (unsigned j = 0; j < 512; ++j) {
        unsigned sc = s[512 + j / 32];
        unsigned u = s[j];
        d[j] = t.win[sc][u];
        if (!t.win_ok[sc][u]) ok = false;
    }
    return ok;
}
bool unpack_latent_ref(const uint8_t *lat, uint16_t *d) {
    bool ok = true;
    const auto &t = ref();
    for (unsigned j = 0; j < 256; ++j) {
        unsigned code = lat[256 + j / 8];
        unsigned lo = lat[j] & 15u, hi = lat[j] >> 4;
        d[2 * j] = t.lat[code][lo];
        d[2 * j + 1] = t.lat[code][hi];
        if (!t.lat_ok[code]) ok = false;
    }
    return ok;
}

// ---- Page packing mirror of C20 hip/cache.hip group<pack> ----
void group_input(uint32_t g, uint16_t latent[512], uint16_t key[128]) {
    static constexpr int vals[17] = {0, 0, 1, -1, 2, -2, 3, -3, 4, -4, 6, -6, 7, -7, 5, -5, 8};
    // Include raw signed zeros explicitly.
    for (unsigned j = 0; j < 512; ++j) {
        if (j < 4) latent[j] = uint16_t(j == 1 ? 0x8000 : 0x0000);
        else latent[j] = bf16_src(float(vals[(g * 7u + j * 13u) % 17u]) / 8.f);
    }
    for (unsigned j = 0; j < 128; ++j) {
        if (j < 2) key[j] = uint16_t(j == 1 ? 0x8000 : 0x0000);
        else key[j] = bf16_src(float(vals[(g * 11u + j * 5u) % 17u]) / 4.f);
    }
}
void pack_latent_group(const uint16_t x[512], uint8_t dst[kLatentBytes], bool *err) {
    bool bad = false;
    for (unsigned g = 0; g < 32; ++g) {
        float peak = 0.f;
        for (unsigned j = 0; j < 16; ++j) {
            float v = Bits::expand(x[16 * g + j]);
            if (!std::isfinite(v)) bad = true;
            peak = std::fmax(peak, std::fabs(v));
        }
        uint8_t code = encode8_src(std::fmax(peak, 6.f * 0x1p-9f) / 6.f);
        dst[256 + g] = code;
        float s = fp8_src(code);
        for (unsigned lane = 8 * g; lane < 8 * g + 8; ++lane) {
            float a = Bits::expand(x[2 * lane]), b = Bits::expand(x[2 * lane + 1]);
            if (!std::isfinite(a) || !std::isfinite(b)) bad = true;
            dst[lane] = uint8_t(encode4_src(a / s) | (encode4_src(b / s) << 4));
        }
    }
    if (err && bad) *err = true;
}
void pack_key_group(const uint16_t key[128], uint8_t dst[kKeyBytes], bool *err) {
    bool bad = false;
    for (unsigned g = 0; g < 4; ++g) {
        float peak = 0.f;
        for (unsigned j = 0; j < 32; ++j) {
            float v = Bits::expand(key[32 * g + j]);
            if (!std::isfinite(v)) bad = true;
            peak = std::fmax(peak, std::fabs(v));
        }
        uint8_t code = ceil_scale_src(std::fmax(peak, 6.f * 0x1p-126f) / 6.f);
        dst[64 + g] = code;
        float s = e8m0_src(code);
        for (unsigned lane = 16 * g; lane < 16 * g + 16; ++lane) {
            float a = Bits::expand(key[2 * lane]), b = Bits::expand(key[2 * lane + 1]);
            if (!std::isfinite(a) || !std::isfinite(b)) bad = true;
            dst[lane] = uint8_t(encode4_src(a / s) | (encode4_src(b / s) << 4));
        }
    }
    if (err && bad) *err = true;
}

uint64_t mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}
std::array<uint8_t, kWindowBytes> packed_at(uint32_t pos) {
    std::array<uint8_t, kWindowBytes> p{};
    uint64_t h = mix64(uint64_t(pos) + 7u);
    for (unsigned j = 0; j < 512; ++j) {
        if ((j & 31u) == 0) h = mix64(h ^ uint64_t(j));
        uint8_t m = uint8_t((h >> ((j & 7u) * 8u)) & 127u);
        if (m == 127u) m = 126u;
        uint8_t sign = uint8_t(((h >> (j & 63u)) & 1u) << 7);
        p[j] = uint8_t(m | sign);
        if (j == 3) p[j] = 0x00;
        if (j == 4) p[j] = 0x80;
    }
    for (unsigned g = 0; g < 16; ++g) {
        h = mix64(h ^ (0x1000u + g));
        p[512 + g] = uint8_t(1u + h % 126u);
    }
    return p;
}

// ---- Sparse synthetic page store; only explicitly written pages materialize ----
struct PageBuf {
    std::array<uint8_t, kPageBytes> data{};
    std::array<uint8_t, 40> written{}; // 320 row bits, 8 rows per byte
    bool row_written(uint32_t row) const {
        return (written[row >> 3] >> (row & 7u)) & 1u;
    }
    void mark_written(uint32_t row) { written[row >> 3] |= uint8_t(1u << (row & 7u)); }
};
struct PageStore {
    std::array<uint32_t, kPageStride> table{};
    std::vector<std::unique_ptr<PageBuf>> pages;
    uint64_t mutation_epoch = 0;
    uint64_t written_rows = 0, written_bytes = 0;
    struct SynthEntry {
        uint64_t key = UINT64_MAX;
        std::array<uint8_t, kLatentBytes> bytes{};
    };
    mutable std::vector<SynthEntry> synth;
    PageStore() : pages(kPageCount) {
        table.fill(UINT32_MAX);
        synth.resize(2048);
    }
    void set_history_pages(uint32_t used) {
        for (uint32_t lp = 0; lp < used && lp < kPageStride; ++lp)
            if (table[lp] >= kPageCount) table[lp] = lp;
    }
    bool resolve(uint32_t group, uint32_t source, uint32_t *page, uint32_t *row) const {
        uint32_t rows_per_page = source == kSource20 ? 128u : 64u;
        uint32_t logical = group / rows_per_page;
        uint32_t p = logical < kPageStride ? table[logical] : UINT32_MAX;
        if (p >= kPageCount) return false;
        *page = p;
        *row = 64u * source + group % rows_per_page;
        return true;
    }
    bool page_present(uint32_t logical) const {
        return logical < kPageStride && table[logical] < kPageCount;
    }
    void allocate_logical(uint32_t logical) {
        if (logical >= kPageStride) return;
        if (table[logical] >= kPageCount) {
            table[logical] = logical;
            mutation_epoch++;
        }
    }
    void materialize(uint32_t page) {
        if (page < kPageCount && !pages[page]) {
            pages[page] = std::make_unique<PageBuf>();
            mutation_epoch++;
        }
    }
    void generate_latent(uint32_t page, uint32_t row, uint8_t out[kLatentBytes]) const {
        uint64_t h = mix64((uint64_t(page) << 20) ^ (uint64_t(row) * 0x9e3779b97f4a7c15ull));
        for (unsigned j = 0; j < 256; j += 8) {
            h = mix64(h + j);
            for (unsigned b = 0; b < 8; ++b) out[j + b] = uint8_t(h >> (8 * b));
        }
        for (unsigned g = 0; g < 32; ++g) {
            h = mix64(h ^ (0x2000u + g));
            out[256 + g] = uint8_t(1u + h % 126u);
        }
    }
    void latent_bytes(uint32_t page, uint32_t row, uint8_t out[kLatentBytes]) const {
        if (page < kPageCount && pages[page] && pages[page]->row_written(row)) {
            std::memcpy(out, pages[page]->data.data() + size_t(row) * kLatentBytes, kLatentBytes);
            return;
        }
        uint64_t key = (uint64_t(page) << 16) | row;
        size_t idx = size_t((key * 0x9e3779b97f4a7c15ull) >> 52) & (synth.size() - 1);
        if (synth[idx].key != key) {
            synth[idx].key = key;
            generate_latent(page, row, synth[idx].bytes.data());
        }
        std::memcpy(out, synth[idx].bytes.data(), kLatentBytes);
    }
    void write_packed_row(uint32_t page, uint32_t source, uint32_t rows_per_page,
                          uint32_t in_page, const uint8_t lat[kLatentBytes],
                          const uint8_t key[kKeyBytes]) {
        (void)rows_per_page;
        materialize(page);
        uint32_t row = 64u * source + in_page;
        auto &p = *pages[page];
        std::memcpy(p.data.data() + size_t(row) * kLatentBytes, lat, kLatentBytes);
        std::memcpy(p.data.data() + kPageKeyOffset + size_t(row) * kKeyBytes, key, kKeyBytes);
        p.mark_written(row);
        written_rows++;
        written_bytes += kLatentBytes + kKeyBytes;
        mutation_epoch++;
    }
};

// ---- LongKvBatch / split plan / index mirrors (C20 runtime_internal.hpp) ----
uint32_t long_attention_rows(uint32_t pos, uint32_t remaining, uint32_t cr) {
    uint32_t rows = std::min(remaining, kAttnLongRowBatch);
    if (rows > 32 && (rows <= 48 || pos + 32 < std::max(kWindow, cr * kIndexTopK))) return 32;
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
    struct Row {
        uint32_t window, windows, selected, picks;
    };
    Row row(uint32_t i) const {
        uint32_t end = pos + i + 1;
        uint32_t groups = cr == 2 ? end / 2 : (cr ? end : 0);
        uint32_t windows = end < kWindow ? end : kWindow;
        return {end - windows - window_start, windows, span + i * max_picks,
                groups < kIndexTopK ? groups : kIndexTopK};
    }
};
inline uint32_t roll_kv_slots(const LongKvBatch &b, uint32_t cap) {
    return cap + b.rows * b.max_picks;
}
struct SplitKv {
    uint32_t win_span = 0, dense = 0, overflow = 0, split = 0, slots = 0;
    bool usable() const { return overflow != 0; }
};
SplitKv split_kv_layout(uint32_t win_span, uint32_t n_run) {
    SplitKv s{};
    if (!win_span || win_span > kSoloKvWidth || n_run > UINT32_MAX - win_span) return s;
    s.win_span = win_span;
    s.slots = win_span + n_run;
    s.dense = std::min(n_run, kSoloKvWidth - win_span);
    s.overflow = n_run - s.dense;
    s.split = win_span + s.dense;
    if (size_t(s.overflow) * (size_t(kHeadDim) * 2u + sizeof(int32_t)) > kTmpBf16Bytes) return {};
    return s;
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
struct SplitReq {
    uint32_t p0 = 0, count = 0, cr = 0;
    bool prefill = false, selected = false, distributed = false, scratch_aligned = false;
};
struct SplitPlan {
    SplitKv layout{};
    bool use = false;
};
SplitPlan split_kv_plan(const SplitReq &q) {
    SplitPlan plan{};
    if (q.distributed || q.selected || !q.prefill || !q.scratch_aligned) return plan;
    if (q.cr != 2 || q.count < 2 || q.count > kAttnBatchRows || q.p0 > 1048576u - q.count)
        return plan;
    uint32_t w_end = q.p0 + q.count - 1;
    uint32_t w_start = q.p0 >= kWindow - 1 ? q.p0 - (kWindow - 1) : 0;
    uint32_t win_span = w_end - w_start + 1;
    uint32_t n_run = (w_end + 1) / 2;
    plan.layout = split_kv_layout(win_span, n_run);
    if (!plan.layout.usable()) return plan;
    uint64_t br = split_kv_batch_rows(q.p0, q.count, q.cr);
    uint64_t sr = uint64_t(win_span) + n_run;
    plan.use = sr * 2u <= br;
    return plan;
}
int32_t shared_kv_index(uint32_t pos, uint32_t col, uint32_t w_start, uint32_t win_span,
                        uint32_t cr, const uint32_t *picks, const int32_t *unpacked) {
    uint32_t lo = pos >= kWindow - 1u ? pos - (kWindow - 1u) : 0;
    uint32_t count = pos + 1 - lo;
    if (col < count) return int32_t(lo - w_start + col);
    uint32_t t = col - count;
    uint32_t available = cr ? (pos + 1) / cr : 0;
    if (t >= kIndexTopK || t >= available) return -1;
    uint32_t group = picks ? picks[t] : t;
    return group < available ? unpacked[win_span + group] : -1;
}
int32_t split_kv_index(uint32_t pos, uint32_t col, uint32_t w_start, uint32_t win_span,
                       uint32_t cr, uint32_t dense, const uint32_t *picks,
                       const int32_t *unpacked, const int32_t *overflow_map) {
    uint32_t lo = pos >= kWindow - 1u ? pos - (kWindow - 1u) : 0;
    uint32_t count = pos + 1 - lo;
    if (col < count) return int32_t(lo - w_start + col);
    uint32_t t = col - count;
    uint32_t available = cr ? (pos + 1) / cr : 0;
    if (t >= kIndexTopK || t >= available) return -1;
    uint32_t group = picks ? picks[t] : t;
    if (group >= available) return -1;
    return group < dense ? unpacked[win_span + group] : overflow_map[group - dense];
}

// ---- Top-k fixtures: deterministic, causal, small working set + page
// boundaries/recent/late pages so every route and page write is exercised ----
enum class TopkMode { kRandom, kPageBoundary, kWide, kFaultFirst0 };
void write_pick(std::vector<int32_t> &row, uint32_t &t, int32_t g) {
    if (t < row.size()) row[t++] = g;
}
void make_topk_row(std::vector<int32_t> &row, uint32_t pos, uint32_t cr, TopkMode mode) {
    row.assign(kIndexTopK, -1);
    uint32_t avail = cr ? (pos + 1) / cr : 0;
    uint32_t picks = std::min(avail, kIndexTopK);
    if (!picks) return;
    uint32_t rows_per_page = cr == 1 ? 128u : 64u;
    uint32_t t = 0;
    if (mode == TopkMode::kFaultFirst0 && picks) write_pick(row, t, int32_t(0));
    if (mode == TopkMode::kRandom) {
        while (t < picks) {
            if ((t % 23u) == 7u) write_pick(row, t, -1);
            else write_pick(row, t, int32_t(mix64((uint64_t(pos) << 20) ^ t) % avail));
        }
        return;
    }
    // Recent groups cross the latest page boundary / newly written page.
    for (uint32_t j = 0; j < 32 && t < picks; ++j) {
        uint32_t g = avail > j ? avail - 1 - (j % 16u) : (j % avail);
        write_pick(row, t, int32_t(g));
    }
    // Page-boundary / spread logical pages, including page 0 and late pages.
    static constexpr uint32_t pages[] = {0, 1, 2, 3, 7, 15, 31, 63, 127, 255,
                                         511, 1023, 1535, 2047, 2559, 3071, 3135,
                                         3136, 3137, 3167, 3168, 3169, 3198, 3199,
                                         3200};
    for (uint32_t pg : pages) {
        for (uint32_t off : {0u, rows_per_page - 1u}) {
            uint32_t g = pg * rows_per_page + off;
            if (g < avail && t < picks) write_pick(row, t, int32_t(g));
        }
    }
    // Small low-numbered ring (immutable synthesized pages, cache-friendly).
    for (uint32_t j = 0; j < 512 && t < picks; ++j) {
        uint32_t g = uint32_t(mix64(uint64_t(pos) * 131u + j * 17u)) % std::min(avail, 512u);
        write_pick(row, t, int32_t(g));
    }
    // Recent 512-group ring and occasional wider spread.
    for (uint32_t j = 0; j < 512 && t < picks; ++j) {
        uint32_t span = std::min(avail, 512u);
        uint32_t base = avail > span ? avail - span : 0;
        uint32_t g = base + uint32_t(mix64(uint64_t(pos) * 977u + j * 29u)) % span;
        write_pick(row, t, int32_t(g));
    }
    while (t < picks) {
        if (mode == TopkMode::kPageBoundary || (t % 31u) == 13u) {
            if ((t % 17u) == 5u) write_pick(row, t, -1);
            else write_pick(row, t, int32_t(mix64((uint64_t(pos) << 20) ^ t) % avail));
        } else {
            uint32_t span = std::min(avail, 2048u);
            uint32_t base = avail > span ? avail - span : 0;
            uint32_t g = base + uint32_t(mix64(uint64_t(pos) * 37u + t)) % span;
            write_pick(row, t, int32_t(g));
        }
    }
}

struct ArmStats {
    uint64_t window_build_calls = 0, ring_update_calls = 0, pack_calls = 0;
    uint64_t producer_calls = 0, remap_calls = 0, consumer_calls = 0;
    uint64_t window_rows = 0, pick_rows = 0, kv_write_bytes = 0;
    uint64_t map_writes = 0, map_write_bytes = 0;
    uint64_t page_groups = 0, page_rows_written = 0, page_write_bytes = 0;
    uint64_t consumer_rows = 0, visible_keys = 0, words_compared = 0;
    uint64_t chunks = 0;
    uint64_t kernel_calls() const {
        return window_build_calls + ring_update_calls + pack_calls + producer_calls +
               remap_calls + consumer_calls;
    }
    ArmStats &operator+=(const ArmStats &o) {
        window_build_calls += o.window_build_calls;
        ring_update_calls += o.ring_update_calls;
        pack_calls += o.pack_calls;
        producer_calls += o.producer_calls;
        remap_calls += o.remap_calls;
        consumer_calls += o.consumer_calls;
        window_rows += o.window_rows;
        pick_rows += o.pick_rows;
        kv_write_bytes += o.kv_write_bytes;
        map_writes += o.map_writes;
        map_write_bytes += o.map_write_bytes;
        page_groups += o.page_groups;
        page_rows_written += o.page_rows_written;
        page_write_bytes += o.page_write_bytes;
        consumer_rows += o.consumer_rows;
        visible_keys += o.visible_keys;
        words_compared += o.words_compared;
        chunks += o.chunks;
        return *this;
    }
};

struct ProducerCache {
    struct Entry {
        uint64_t key = UINT64_MAX;
        std::array<uint16_t, kHeadDim> words{};
        bool ok = false;
    };
    std::vector<Entry> e;
    ProducerCache() : e(8192) {}
    const Entry &get(const PageStore &pg, uint32_t page, uint32_t row) {
        uint64_t key = (uint64_t(page) << 16) | row;
        size_t idx = size_t((key * 0x9e3779b97f4a7c15ull) >> 51) & (e.size() - 1);
        Entry &ent = e[idx];
        if (ent.key != key) {
            uint8_t lat[kLatentBytes];
            pg.latent_bytes(page, row, lat);
            ent.ok = unpack_latent_src(lat, ent.words.data());
            ent.key = key;
        }
        return ent;
    }
};
struct OracleCache {
    struct Entry {
        uint64_t key = UINT64_MAX;
        std::array<uint16_t, kHeadDim> words{};
        bool ok = false;
    };
    std::vector<Entry> e;
    OracleCache() : e(8192) {}
    const Entry &get(const PageStore &pg, uint32_t page, uint32_t row) {
        uint64_t key = (uint64_t(page) << 16) | row;
        size_t idx = size_t((key * 0x9e3779b97f4a7c15ull) >> 51) & (e.size() - 1);
        Entry &ent = e[idx];
        if (ent.key != key) {
            uint8_t lat[kLatentBytes];
            pg.latent_bytes(page, row, lat);
            ent.ok = unpack_latent_ref(lat, ent.words.data());
            ent.key = key;
        }
        return ent;
    }
};

struct LayerState {
    uint32_t cr = 0, source = 0, tokens = 0;
    uint32_t rows_per_page = 64;
    uint32_t history_pages = 0;
    std::vector<uint8_t> ring;
    std::vector<uint8_t> window_tmp;
    PageStore pages;
    uint64_t groups_ever = 0;
    uint64_t page_rows_ever = 0;
    bool pair_pending = false;
    uint32_t pending_pos = 0;
    LayerState(uint32_t ratio, uint32_t src, uint32_t history)
        : cr(ratio), source(src), tokens(history),
          rows_per_page(src == kSource20 ? 128u : 64u) {
        ring.assign(size_t(kWindow) * kWindowBytes, 0);
        uint32_t start = history > kWindow ? history - kWindow : 0;
        for (uint32_t pos = start; pos < history; ++pos) {
            auto p = packed_at(pos);
            std::memcpy(ring.data() + size_t(pos % kWindow) * kWindowBytes, p.data(),
                        kWindowBytes);
        }
        uint32_t used = (history + kWindow - 1u) / kWindow;
        history_pages = used;
        pages.set_history_pages(used);
        groups_ever = cr == 2 ? history / 2u : (cr == 1 ? history : 0u);
        pair_pending = (cr == 2 && (history & 1u) != 0u);
        pending_pos = pair_pending ? history - 1u : 0u;
    }
};

struct PreparedRun {
    uint32_t p0 = 0, cnt = 0, cr = 0, source = 0;
    uint32_t w_start = 0, win_span = 0;
    const PageStore *pages = nullptr;
    const uint8_t *window_tmp = nullptr;
    std::vector<uint16_t> window_oracle;
    std::vector<uint8_t> window_ok;
    bool window_error = false;
    ArmStats prep;
    uint64_t state_hash = 0;
    TopkMode topk_mode = TopkMode::kWide;
};

uint64_t fnv_bytes(uint64_t h, const void *p, size_t n) {
    const auto *b = static_cast<const uint8_t *>(p);
    for (size_t i = 0; i < n; ++i) {
        h ^= b[i];
        h *= 1099511628211ull;
    }
    return h;
}
uint64_t hash_state(const LayerState &st) {
    uint64_t h = 1469598103934665603ull;
    h = fnv_bytes(h, st.ring.data(), st.ring.size());
    h = fnv_bytes(h, st.pages.table.data(), st.pages.table.size() * sizeof(uint32_t));
    uint64_t misc[4] = {st.tokens, st.groups_ever, st.page_rows_ever,
                        uint64_t(st.pair_pending ? 1u : 0u) | (uint64_t(st.pending_pos) << 32)};
    h = fnv_bytes(h, misc, sizeof(misc));
    for (uint32_t p = 0; p < kPageCount; ++p) {
        if (st.pages.pages[p]) {
            uint64_t tag = p;
            h = fnv_bytes(h, &tag, sizeof(tag));
            h = fnv_bytes(h, st.pages.pages[p]->data.data(), kPageBytes);
            h = fnv_bytes(h, st.pages.pages[p]->written.data(),
                          st.pages.pages[p]->written.size());
        }
    }
    return h;
}

bool prepare_run(LayerState &st, uint32_t p0, uint32_t cnt, uint32_t cr, uint32_t source,
                 bool write_pages, TopkMode mode, PreparedRun &pr) {
    if (p0 != st.tokens || p0 > 1048576u - cnt || cnt == 0) return false;
    pr = {};
    pr.p0 = p0;
    pr.cnt = cnt;
    pr.cr = cr;
    pr.source = source;
    pr.pages = &st.pages;
    pr.topk_mode = mode;
    pr.w_start = p0 >= kWindow - 1 ? p0 - (kWindow - 1u) : 0;
    pr.win_span = p0 + cnt - pr.w_start;
    st.window_tmp.resize(size_t(pr.win_span) * kWindowBytes);
    for (uint32_t t = 0; t < pr.win_span; ++t) {
        uint32_t pos = pr.w_start + t;
        if (pos < p0) {
            std::memcpy(st.window_tmp.data() + size_t(t) * kWindowBytes,
                        st.ring.data() + size_t(pos % kWindow) * kWindowBytes, kWindowBytes);
        } else {
            auto p = packed_at(pos);
            std::memcpy(st.window_tmp.data() + size_t(t) * kWindowBytes, p.data(), kWindowBytes);
        }
    }
    uint32_t tail = std::min(cnt, kWindow);
    uint32_t skip = cnt - tail;
    for (uint32_t j = 0; j < tail; ++j) {
        uint32_t pos = p0 + skip + j;
        auto p = packed_at(pos);
        std::memcpy(st.ring.data() + size_t(pos % kWindow) * kWindowBytes, p.data(),
                    kWindowBytes);
    }
    pr.window_tmp = st.window_tmp.data();
    pr.prep.window_build_calls = 1;
    pr.prep.ring_update_calls = 1;
    pr.window_oracle.resize(size_t(pr.win_span) * kHeadDim);
    pr.window_ok.resize(pr.win_span);
    for (uint32_t t = 0; t < pr.win_span; ++t) {
        pr.window_ok[t] = unpack_window_ref(st.window_tmp.data() + size_t(t) * kWindowBytes,
                                            pr.window_oracle.data() + size_t(t) * kHeadDim)
                              ? 1
                              : 0;
        pr.window_error |= !pr.window_ok[t];
    }
    // Completed-group bookkeeping and exact page writes (C20 forward.cpp).
    uint32_t gcount = cr == 2 ? (p0 + cnt) / 2u - p0 / 2u : (cr == 1 ? cnt : 0u);
    uint32_t gstart = cr == 2 ? p0 / 2u : (cr == 1 ? p0 : 0u);
    pr.prep.page_groups = gcount;
    pr.prep.pack_calls = (write_pages && gcount) ? (gcount + 63u) / 64u : 0u;
    uint64_t before_rows = st.pages.written_rows;
    uint64_t before_bytes = st.pages.written_bytes;
    if (write_pages) {
        uint32_t used = (p0 + cnt + kWindow - 1u) / kWindow;
        for (uint32_t lp = 0; lp < used && lp < kPageStride; ++lp)
            st.pages.allocate_logical(lp);
    }
    if (write_pages && gcount) {
        for (uint32_t j = 0; j < gcount; ++j) {
            uint32_t g = gstart + j;
            uint32_t logical = g / st.rows_per_page;
            st.pages.allocate_logical(logical);
            uint32_t page = st.pages.table[logical];
            if (page >= kPageCount) return false;
            uint16_t lat_in[kHeadDim], key_in[128];
            uint8_t lat[kLatentBytes], key[kKeyBytes];
            bool err = false;
            group_input(g, lat_in, key_in);
            pack_latent_group(lat_in, lat, &err);
            pack_key_group(key_in, key, &err);
            if (err) return false;
            uint32_t in_page = g % st.rows_per_page;
            st.pages.write_packed_row(page, source, st.rows_per_page, in_page, lat, key);
        }
    }
    pr.prep.page_rows_written = st.pages.written_rows - before_rows;
    pr.prep.page_write_bytes = st.pages.written_bytes - before_bytes;
    st.tokens = p0 + cnt;
    st.groups_ever += gcount;
    st.page_rows_ever = st.pages.written_rows;
    if (cr == 2) {
        st.pair_pending = ((p0 + cnt) & 1u) != 0u;
        st.pending_pos = st.pair_pending ? p0 + cnt - 1u : 0u;
    } else {
        st.pair_pending = false;
        st.pending_pos = 0;
    }
    pr.state_hash = hash_state(st);
    return true;
}

struct CheckResult {
    uint32_t arm = 0;
    bool expect_fail = false;
    bool ok = true;
    bool expected_error = false, producer_error = false, consumer_error = false;
    uint64_t key_mismatch = 0, word_mismatch = 0, extra_reads = 0, range_errors = 0;
    uint64_t alias_collisions = 0, rows = 0, visible_keys = 0, words_compared = 0;
    uint64_t map_checks = 0, map_mismatch = 0;
    std::string first_fail;
    ArmStats stats;

    bool rejected() const {
        return key_mismatch || word_mismatch || extra_reads || range_errors ||
               alias_collisions || map_mismatch;
    }
    void fail(const char *what, uint32_t row, uint32_t col, int64_t detail = 0) {
        if (first_fail.empty()) {
            char buf[160];
            std::snprintf(buf, sizeof(buf), "%s row=%u col=%u detail=%lld", what, row, col,
                          (long long)detail);
            first_fail = buf;
        }
        ok = false;
    }
};

bool read_rejected(const CheckResult &cr) {
    return cr.key_mismatch || cr.word_mismatch || cr.extra_reads || cr.range_errors ||
           cr.map_mismatch;
}

enum Arm : uint32_t { kOriginal = 0, kC19 = 1, kRoll191 = 2, kRoll190 = 3 };
const char *arm_name(Arm a) {
    switch (a) {
    case kOriginal: return "original";
    case kC19: return "C19";
    case kRoll191: return "roll191";
    case kRoll190: return "roll190";
    }
    return "?";
}

struct Route {
    bool shared = false;
    bool selected = false;
    bool split = false;
    bool roll = false;
    bool single = false;
    SplitKv layout{};
};

Route route_for(uint32_t p0, uint32_t cnt, uint32_t cr, bool prefill, bool distributed,
                bool stable, bool force_unselected, Arm arm) {
    Route r{};
    if (cnt == 1) {
        r.single = true;
        return r;
    }
    uint32_t w_end = p0 + cnt - 1;
    uint32_t w_start = p0 >= kWindow - 1 ? p0 - (kWindow - 1u) : 0;
    uint32_t win_span = w_end - w_start + 1;
    uint32_t n_run = cr ? (w_end + 1) / cr : 0;
    uint32_t total_width = win_span + n_run;
    if (!force_unselected) {
        r.shared = cnt <= kAttnBatchRows && total_width <= kSoloKvWidth &&
                   (total_width <= 2 * kAttnBatchRows ||
                    (stable && n_run <= cnt * kIndexTopK));
        r.selected = !r.shared && stable && cnt * (kWindow + kIndexTopK) <= kSoloKvWidth;
    }
    if (arm != kOriginal) {
        SplitReq sr{p0, cnt, cr, prefill, r.selected, distributed, true};
        SplitPlan sp = split_kv_plan(sr);
        if (sp.use) {
            r.split = true;
            r.layout = sp.layout;
        }
    }
    if (!r.shared && !r.selected && !r.split && (arm == kRoll191 || arm == kRoll190))
        r.roll = true;
    return r;
}

struct ExpectCol {
    bool visible = false;
    bool hi = false;
    bool invalid_scale = false;
    int32_t slot = 0;
    const uint16_t *words = nullptr;
};

void verify_col(CheckResult &cr, uint32_t row, uint32_t col, const ExpectCol &exp,
                int32_t actual, const uint16_t *actual_words) {
    if (exp.invalid_scale) cr.expected_error = true;
    if (actual >= 0) {
        cr.visible_keys++;
        if (!exp.visible) {
            cr.extra_reads++;
            cr.fail("extra_read", row, col, actual);
            return;
        }
        if (actual != exp.slot) {
            cr.key_mismatch++;
            cr.fail("slot_mismatch", row, col, actual);
        }
        if (!actual_words) {
            cr.range_errors++;
            cr.fail("no_row", row, col, actual);
            return;
        }
        cr.words_compared += kHeadDim;
        if (std::memcmp(actual_words, exp.words, kHeadDim * sizeof(uint16_t)) != 0) {
            unsigned wi = 0;
            while (wi < kHeadDim && actual_words[wi] == exp.words[wi]) ++wi;
            cr.word_mismatch++;
            cr.fail("bf16_word_mismatch", row, col,
                    (int64_t(actual_words[wi]) << 16) | exp.words[wi]);
        }
    } else {
        if (exp.visible) {
            cr.key_mismatch++;
            cr.fail("missed_visible_key", row, col, actual);
        }
    }
}

// The actual downstream reader: attention_index/visible + attention_row<Split>.
// Each caller validates the raw index against n, then selects the bank base and
// touches all 512 words.

void consume_batch_rows(const LayerState & /*st*/, const PreparedRun &pr, const LongKvBatch &b,
                        uint32_t topk_row_base, const std::vector<int32_t> &topk,
                        const uint16_t *kv, const int32_t *idx, uint32_t n, bool roll,
                        uint32_t cap, CheckResult &cr, OracleCache &oc, uint32_t first_row_abs,
                        bool stop_early) {
    for (uint32_t bi = 0; bi < b.rows; ++bi) {
        if (stop_early && read_rejected(cr)) break;
        LongKvBatch::Row row = b.row(bi);
        const int32_t *ir = idx + size_t(bi) * b.stride;
        const int32_t *trow = topk.empty()
                                  ? nullptr
                                  : topk.data() +
                                        size_t(topk_row_base + bi) * kIndexTopK;
        cr.rows++;
        cr.stats.consumer_rows++;
        for (uint32_t col = 0; col < b.stride; ++col) {
            if (stop_early && read_rejected(cr)) break;
            ExpectCol exp{};
            if (col < row.windows) {
                uint32_t abs = b.window_start + row.window + col;
                uint32_t woff = abs - pr.w_start;
                exp.visible = true;
                exp.slot = roll ? int32_t(abs % cap) : int32_t(row.window + col);
                exp.words = pr.window_oracle.data() + size_t(woff) * kHeadDim;
                exp.invalid_scale = !pr.window_ok[woff];
            } else {
                uint32_t t = col - row.windows;
                if (trow && t < b.max_picks && t < row.picks) {
                    int32_t g = trow[t];
                    if (g >= 0) {
                        uint32_t page = 0, prow = 0;
                        if (pr.pages->resolve(uint32_t(g), pr.source, &page, &prow)) {
                            const OracleCache::Entry &oe = oc.get(*pr.pages, page, prow);
                            exp.visible = true;
                            exp.slot = int32_t((roll ? cap : b.span) + bi * b.max_picks + t);
                            exp.words = oe.words.data();
                            exp.invalid_scale = !oe.ok;
                        }
                    }
                }
            }
            int32_t raw = ir[col];
            int32_t actual = raw;
            if (raw < -1 || raw >= int32_t(n)) {
                cr.consumer_error = true;
                cr.range_errors++;
                cr.fail("visible_reject", first_row_abs + bi, col, raw);
                actual = -1;
            }
            const uint16_t *aw = nullptr;
            if (actual >= 0) aw = kv + size_t(actual) * kHeadDim;
            verify_col(cr, first_row_abs + bi, col, exp, actual, aw);
        }
    }
}

bool gather_producer(const PageStore &pg, uint32_t source, int32_t group, uint16_t *d,
                     int32_t *out, int32_t idxv, bool deferred, ProducerCache &pc) {
    if (group < 0) {
        zero_kv_row(d);
        *out = -1;
        return true;
    }
    uint32_t page = 0, row = 0;
    if (!pg.resolve(uint32_t(group), source, &page, &row)) {
        zero_kv_row(d);
        *out = -1;
        return true;
    }
    const ProducerCache::Entry &ent = pc.get(pg, page, row);
    std::memcpy(d, ent.words.data(), kHeadDim * sizeof(uint16_t));
    if (deferred) {
        *out = ent.ok ? idxv : kInvalidScale;
    } else {
        *out = idxv;
    }
    return ent.ok;
}

struct Scratch {
    std::vector<uint8_t> tmp;
    std::vector<int32_t> idx_batch;
    std::vector<uint16_t> bank;
    std::vector<int32_t> map;
    Scratch()
        : tmp(kTmpBf16Bytes),
          idx_batch(size_t(kAttnBatchRows) * (kWindow + kIndexTopK), 0x5a5a5a5a),
          bank(size_t(kSoloKvWidth) * kHeadDim, 0xa5a5),
          map(kSoloKvWidth, 0x5a5a5a5a) {}
};

template <uint32_t Cap>
void run_batch_core(const LayerState &st, const PreparedRun &pr, Route route, Arm arm,
                    bool expect_fail, bool stop_early, CheckResult &cr, Scratch *scratch) {
    (void)expect_fail;
    ProducerCache pc;
    OracleCache oc;
    const uint32_t p0 = pr.p0, cnt = pr.cnt, crv = pr.cr;
    bool reuse = false;
    bool roll = route.roll && (arm == kRoll191 || arm == kRoll190);
    uint32_t max_rows = 0;
    for (uint32_t off = 0; off < cnt;) {
        LongKvBatch b(p0 + off, cnt - off, crv);
        max_rows = std::max(max_rows, roll ? Cap + b.rows * b.max_picks : b.slots());
        off += b.rows;
    }
    std::vector<uint16_t> kv_store;
    std::vector<int32_t> idx_store(size_t(kAttnLongRowBatch) * (kWindow + kIndexTopK), 0x5a5a5a5a);
    uint16_t *kv = nullptr;
    int32_t *idx_buf = nullptr;
    if (scratch) {
        if (size_t(max_rows) * kHeadDim * sizeof(uint16_t) > scratch->tmp.size() ||
            idx_store.size() > scratch->idx_batch.size()) {
            cr.fail("scratch_capacity", 0, 0, int64_t(max_rows));
            return;
        }
        kv = reinterpret_cast<uint16_t *>(scratch->tmp.data());
        idx_buf = scratch->idx_batch.data();
    } else {
        kv_store.assign(size_t(max_rows) * kHeadDim, 0xa5a5);
        kv = kv_store.data();
        idx_buf = idx_store.data();
    }
    std::vector<int32_t> topk(size_t(kAttnLongRowBatch) * kIndexTopK, -1);
    uint32_t off = 0;
    std::vector<int32_t> tmp_row(kIndexTopK, -1);
    while (off < cnt) {
        if (stop_early && cr.rejected()) break;
        LongKvBatch b(p0 + off, cnt - off, crv);
        for (uint32_t bi = 0; bi < b.rows; ++bi) {
            make_topk_row(tmp_row, b.pos + bi, crv, pr.topk_mode);
            std::memcpy(topk.data() + size_t(bi) * kIndexTopK, tmp_row.data(),
                        kIndexTopK * sizeof(int32_t));
        }
        if (!scratch)
            std::fill(idx_buf, idx_buf + idx_store.size(), 0x5a5a5a5a);
        uint32_t wblocks = (roll && off != 0) ? 1u : (b.span + b.rows - 1) / b.rows;
        cr.stats.producer_calls++;
        cr.stats.chunks++;
        std::vector<int32_t> alias_seen(roll ? Cap : 0u, -1);
        bool chunk_ok = true;
        for (uint32_t bi = 0; bi < b.rows; ++bi) {
            auto row = b.row(bi);
            int32_t *indices = idx_buf + size_t(bi) * b.stride;
            for (uint32_t block = 0; block < wblocks; ++block) {
                uint32_t slot = block * b.rows + bi;
                uint32_t count = (roll && off != 0) ? b.rows : b.span;
                if (slot >= count) continue;
                uint32_t woff = roll ? b.span - count + slot : slot;
                uint32_t dst = roll ? (b.window_start + woff) % Cap : woff;
                if (roll) {
                    if (alias_seen[dst] != -1 && alias_seen[dst] != int32_t(woff)) {
                        cr.alias_collisions++;
                        cr.fail("window_slot_alias", b.pos + bi, dst, alias_seen[dst]);
                    }
                    alias_seen[dst] = int32_t(woff);
                }
                bool ok = unpack_window_src(
                    pr.window_tmp + size_t(b.window_start - pr.w_start + woff) * kWindowBytes,
                    kv + size_t(dst) * kHeadDim);
                chunk_ok &= ok;
                cr.stats.window_rows++;
                cr.stats.kv_write_bytes += kHeadDim * 2u;
                const uint8_t *wrow = pr.window_tmp +
                                      size_t(b.window_start - pr.w_start + woff) * kWindowBytes;
                (void)wrow;
                if (block == 0) {
                    for (uint32_t col = 0; col < 256; ++col) {
                        if (col < row.windows) {
                            int32_t base = roll
                                ? int32_t((b.window_start + row.window) % Cap)
                                : int32_t(row.window);
                            int32_t v = base + int32_t(col);
                            if (roll && v >= int32_t(Cap)) v -= int32_t(Cap);
                            indices[col] = v;
                            cr.stats.map_writes++;
                            cr.stats.map_write_bytes += sizeof(int32_t);
                        } else if (col + b.max_picks < b.stride) {
                            indices[col + b.max_picks] = -1;
                            cr.stats.map_writes++;
                            cr.stats.map_write_bytes += sizeof(int32_t);
                        }
                    }
                }
            }
            if (!reuse) {
                for (uint32_t t = 0; t < b.max_picks; ++t) {
                    uint32_t slot = uint32_t(roll ? Cap : b.span) + bi * b.max_picks + t;
                    uint16_t *d = kv + size_t(slot) * kHeadDim;
                    int32_t *out = indices + row.windows + t;
                    cr.stats.pick_rows++;
                    cr.stats.kv_write_bytes += kHeadDim * 2u;
                    cr.stats.map_writes++;
                    cr.stats.map_write_bytes += sizeof(int32_t);
                    if (t >= row.picks) {
                        zero_kv_row(d);
                        *out = -1;
                        continue;
                    }
                    int32_t group = topk[size_t(bi) * kIndexTopK + t];
                    bool ok = gather_producer(*pr.pages, pr.source, group, d, out,
                                              int32_t(slot), false, pc);
                    chunk_ok &= ok;
                }
            }
        }
        cr.producer_error |= !chunk_ok;
        cr.expected_error |= pr.window_error;
        uint32_t n = roll ? roll_kv_slots(b, Cap) : b.slots();
        consume_batch_rows(st, pr, b, 0, topk, kv, idx_buf, n, roll, Cap, cr,
                           oc, b.pos, stop_early);
        cr.stats.consumer_calls++;
        off += b.rows;
    }
}

void run_selected_core(const LayerState &st, const PreparedRun &pr, Arm arm, bool expect_fail,
                       bool stop_early, CheckResult &cr, Scratch *scratch) {
    ProducerCache pc;
    OracleCache oc;
    uint32_t p0 = pr.p0, cnt = pr.cnt, crv = pr.cr;
    uint32_t total_slots = 0;
    for (uint32_t off = 0; off < cnt;) {
        LongKvBatch b(p0 + off, cnt - off, crv);
        total_slots += b.slots();
        off += b.rows;
    }
    std::vector<uint16_t> bank_store;
    std::vector<int32_t> map_store;
    uint16_t *bank = nullptr;
    int32_t *map = nullptr;
    const size_t map_need = size_t(cnt) * (kWindow + kIndexTopK);
    if (scratch) {
        if (total_slots > kSoloKvWidth || map_need > scratch->map.size()) {
            cr.fail("selected_scratch_capacity", 0, 0, int64_t(total_slots));
            return;
        }
        bank = scratch->bank.data();
        map = scratch->map.data();
    } else {
        bank_store.assign(size_t(total_slots) * kHeadDim, 0xa5a5);
        map_store.assign(map_need, 0x5a5a5a5a);
        bank = bank_store.data();
        map = map_store.data();
    }
    std::vector<int32_t> topk(size_t(kAttnLongRowBatch) * kIndexTopK, -1);
    std::vector<int32_t> tmp_row(kIndexTopK, -1);
    uint32_t off = 0, used = 0;
    while (off < cnt) {
        LongKvBatch b(p0 + off, cnt - off, crv);
        for (uint32_t bi = 0; bi < b.rows; ++bi) {
            make_topk_row(tmp_row, b.pos + bi, crv, pr.topk_mode);
            std::memcpy(topk.data() + size_t(bi) * kIndexTopK, tmp_row.data(),
                        kIndexTopK * sizeof(int32_t));
        }
        uint16_t *kv_batch = bank + size_t(used) * kHeadDim;
        int32_t *indices = map + size_t(off) * (kWindow + kIndexTopK);
        cr.stats.producer_calls++;
        cr.stats.chunks++;
        bool chunk_ok = true;
        for (uint32_t bi = 0; bi < b.rows; ++bi) {
            auto rw = b.row(bi);
            int32_t *idx = indices + size_t(bi) * b.stride;
            for (uint32_t block = 0; block < (b.span + b.rows - 1) / b.rows; ++block) {
                uint32_t slot = block * b.rows + bi;
                if (slot >= b.span) continue;
                bool ok = unpack_window_src(
                    pr.window_tmp + size_t(b.window_start - pr.w_start + slot) * kWindowBytes,
                    kv_batch + size_t(slot) * kHeadDim);
                chunk_ok &= ok;
                cr.stats.window_rows++;
                cr.stats.kv_write_bytes += kHeadDim * 2u;
                if (block == 0) {
                    for (uint32_t col = 0; col < 256; ++col) {
                        if (col < rw.windows) {
                            idx[col] = int32_t(rw.window + col);
                            cr.stats.map_writes++;
                            cr.stats.map_write_bytes += sizeof(int32_t);
                        } else if (col + b.max_picks < b.stride) {
                            idx[col + b.max_picks] = -1;
                            cr.stats.map_writes++;
                            cr.stats.map_write_bytes += sizeof(int32_t);
                        }
                    }
                }
            }
            for (uint32_t t = 0; t < b.max_picks; ++t) {
                uint32_t slot = b.span + bi * b.max_picks + t;
                uint16_t *d = kv_batch + size_t(slot) * kHeadDim;
                int32_t *out = idx + rw.windows + t;
                cr.stats.pick_rows++;
                cr.stats.kv_write_bytes += kHeadDim * 2u;
                cr.stats.map_writes++;
                cr.stats.map_write_bytes += sizeof(int32_t);
                if (t >= rw.picks) {
                    zero_kv_row(d);
                    *out = -1;
                    continue;
                }
                int32_t group = topk[size_t(bi) * kIndexTopK + t];
                bool ok = gather_producer(*pr.pages, pr.source, group, d, out, int32_t(slot),
                                          false, pc);
                chunk_ok &= ok;
            }
        }
        cr.producer_error |= !chunk_ok;
        cr.expected_error |= pr.window_error;
        consume_batch_rows(st, pr, b, 0, topk, kv_batch, indices, b.slots(), false, 0, cr, oc,
                           b.pos, stop_early);
        cr.stats.consumer_calls++;
        used += b.slots();
        off += b.rows;
    }
    (void)arm;
    (void)expect_fail;
}

// Helper used only to report map_fail col; keeps call sites terse.
inline uint32_t frame_col(uint32_t v) { return v; }

void consume_split_rows(const LayerState & /*st*/, const PreparedRun &pr, const LongKvBatch &b,
                        uint32_t topk_row_base, const std::vector<int32_t> &topk,
                        const uint16_t *bank, const uint16_t *hi, const int32_t *indices,
                        const SplitKv &lay, CheckResult &cr, OracleCache &oc, uint32_t first_abs,
                        bool stop_early) {
    for (uint32_t bi = 0; bi < b.rows; ++bi) {
        if (stop_early && read_rejected(cr)) break;
        uint32_t pos = b.pos + bi;
        uint32_t lo = pos >= kWindow - 1u ? pos - (kWindow - 1u) : 0;
        uint32_t wcount = pos + 1u - lo;
        const int32_t *ir = indices + size_t(bi) * b.stride;
        const int32_t *trow = topk.data() + size_t(topk_row_base + bi) * kIndexTopK;
        cr.rows++;
        cr.stats.consumer_rows++;
        for (uint32_t col = 0; col < b.stride; ++col) {
            if (stop_early && read_rejected(cr)) break;
            ExpectCol exp{};
            if (col < wcount) {
                uint32_t abs = lo + col;
                uint32_t woff = abs - pr.w_start;
                exp.visible = true;
                exp.slot = int32_t(woff);
                exp.words = pr.window_oracle.data() + size_t(woff) * kHeadDim;
                exp.invalid_scale = !pr.window_ok[woff];
            } else {
                uint32_t t = col - wcount;
                uint32_t available = pr.cr ? (pos + 1) / pr.cr : 0;
                if (t < kIndexTopK && t < available) {
                    uint32_t g = uint32_t(trow[t]);
                    if (g < available) {
                        uint32_t page = 0, prow = 0;
                        bool present = pr.pages->resolve(g, pr.source, &page, &prow);
                        if (!present) {
                            // missing page: map -1, masked, no error
                        } else {
                            const OracleCache::Entry &oe = oc.get(*pr.pages, page, prow);
                            if (!oe.ok) {
                                exp.invalid_scale = true; // map -2 -> remap rejects -> masked
                            } else if (g < lay.dense) {
                                exp.visible = true;
                                exp.hi = false;
                                exp.slot = int32_t(lay.win_span + g);
                                exp.words = oe.words.data();
                            } else {
                                exp.visible = true;
                                exp.hi = true;
                                exp.slot = int32_t(lay.split + (g - lay.dense));
                                exp.words = oe.words.data();
                            }
                        }
                    }
                }
            }
            int32_t raw = ir[col];
            int32_t actual = raw;
            if (raw < -1 || raw >= int32_t(lay.slots)) {
                cr.consumer_error = true;
                cr.range_errors++;
                cr.fail("visible_reject", first_abs + bi, col, raw);
                actual = -1;
            }
            const uint16_t *aw = nullptr;
            if (actual >= 0) {
                if (actual < int32_t(lay.split)) {
                    aw = bank + size_t(actual) * kHeadDim;
                } else {
                    uint32_t hirow = uint32_t(actual) - lay.split;
                    if (hirow >= lay.overflow) {
                        cr.range_errors++;
                        cr.fail("split_hi_bounds", first_abs + bi, col, actual);
                        actual = -1;
                    } else {
                        aw = hi + size_t(hirow) * kHeadDim;
                    }
                }
            }
            if (exp.hi && actual >= 0 && actual < int32_t(lay.split)) {
                cr.key_mismatch++;
                cr.fail("split_base_mismatch", first_abs + bi, col, actual);
            }
            verify_col(cr, first_abs + bi, col, exp, actual, aw);
        }
    }
}

void run_split_core(const LayerState &st, const PreparedRun &pr, Route route, Arm arm,
                    bool expect_fail, bool stop_early, CheckResult &cr, Scratch *scratch) {
    (void)arm;
    (void)expect_fail;
    ProducerCache pc;
    OracleCache oc;
    const SplitKv lay = route.layout;
    std::vector<uint16_t> bank_store;
    std::vector<uint16_t> hi_store;
    std::vector<int32_t> map_store;
    std::vector<int32_t> hi_idx_store;
    uint16_t *bank = nullptr;
    uint16_t *hi = nullptr;
    int32_t *map = nullptr;
    int32_t *hi_idx = nullptr;
    if (scratch) {
        size_t hi_bytes = size_t(lay.overflow) * kHeadDim * sizeof(uint16_t);
        size_t hi_idx_bytes = size_t(lay.overflow) * sizeof(int32_t);
        if (lay.split > kSoloKvWidth || hi_bytes + hi_idx_bytes > scratch->tmp.size() ||
            size_t(pr.cnt) * (kWindow + kIndexTopK) > scratch->idx_batch.size()) {
            cr.fail("split_scratch_capacity", 0, 0, int64_t(lay.split));
            return;
        }
        bank = scratch->bank.data();
        map = scratch->map.data();
        hi = reinterpret_cast<uint16_t *>(scratch->tmp.data());
        hi_idx = reinterpret_cast<int32_t *>(scratch->tmp.data() + hi_bytes);
    } else {
        bank_store.assign(size_t(lay.split) * kHeadDim, 0xa5a5);
        hi_store.assign(size_t(lay.overflow) * kHeadDim, 0xa5a5);
        map_store.assign(lay.split, -7);
        hi_idx_store.assign(lay.overflow, -7);
        bank = bank_store.data();
        hi = hi_store.data();
        map = map_store.data();
        hi_idx = hi_idx_store.data();
    }
    bool err = false;
    // k_attn_kv_split_build (win + dense + overflow).
    for (uint32_t row = 0; row < lay.win_span; ++row) {
        bool ok = unpack_window_src(pr.window_tmp + size_t(row) * kWindowBytes,
                                    bank + size_t(row) * kHeadDim);
        err |= !ok;
        map[row] = int32_t(row);
        cr.stats.window_rows++;
        cr.stats.kv_write_bytes += kHeadDim * 2u;
        cr.stats.map_writes++;
        cr.stats.map_write_bytes += sizeof(int32_t);
    }
    for (uint32_t g = 0; g < lay.dense; ++g) {
        uint32_t slot = lay.win_span + g;
        int32_t out = -7;
        (void)gather_producer(*pr.pages, pr.source, int32_t(g),
                              bank + size_t(slot) * kHeadDim, &out, int32_t(slot), true,
                              pc);
        map[slot] = out;
        cr.stats.pick_rows++;
        cr.stats.kv_write_bytes += kHeadDim * 2u;
        cr.stats.map_writes++;
        cr.stats.map_write_bytes += sizeof(int32_t);
    }
    for (uint32_t o = 0; o < lay.overflow; ++o) {
        int32_t out = -7;
        (void)gather_producer(*pr.pages, pr.source, int32_t(lay.dense + o),
                              hi + size_t(o) * kHeadDim, &out,
                              int32_t(lay.split + o), true, pc);
        hi_idx[o] = out;
        cr.stats.pick_rows++;
        cr.stats.kv_write_bytes += kHeadDim * 2u;
        cr.stats.map_writes++;
        cr.stats.map_write_bytes += sizeof(int32_t);
    }
    // Verify all producer map entries independently (no decode needed for map).
    for (uint32_t g = 0; g < lay.dense; ++g) {
        uint32_t slot = lay.win_span + g;
        int32_t expect = -1;
        uint32_t page = 0, prow = 0;
        if (pr.pages->resolve(g, pr.source, &page, &prow)) {
            uint8_t lat[kLatentBytes];
            pr.pages->latent_bytes(page, prow, lat);
            bool ok = true;
            for (unsigned s = 0; s < 32; ++s)
                if (!valid_latent_scale(lat[256 + s])) ok = false;
            expect = ok ? int32_t(slot) : kInvalidScale;
        }
        cr.map_checks++;
        if (map[slot] != expect) {
            cr.map_mismatch++;
            cr.fail("split_map_dense", g, frame_col(0), expect);
        }
    }
    for (uint32_t o = 0; o < lay.overflow; ++o) {
        uint32_t g = lay.dense + o;
        int32_t expect = -1;
        uint32_t page = 0, prow = 0;
        if (pr.pages->resolve(g, pr.source, &page, &prow)) {
            uint8_t lat[kLatentBytes];
            pr.pages->latent_bytes(page, prow, lat);
            bool ok = true;
            for (unsigned s = 0; s < 32; ++s)
                if (!valid_latent_scale(lat[256 + s])) ok = false;
            expect = ok ? int32_t(lay.split + o) : kInvalidScale;
        }
        cr.map_checks++;
        if (hi_idx[o] != expect) {
            cr.map_mismatch++;
            cr.fail("split_map_overflow", o, frame_col(0), expect);
        }
    }
    cr.producer_error |= err;
    cr.expected_error |= pr.window_error;
    cr.stats.producer_calls++; // k_attn_kv_split_build
    // Phase 1: stage every remap before any attention launch.
    std::vector<int32_t> attn_store(size_t(pr.cnt) * (kWindow + kIndexTopK), 0x5a5a5a5a);
    int32_t *attn_idx = scratch ? scratch->idx_batch.data() : attn_store.data();
    std::vector<int32_t> topk(size_t(kAttnLongRowBatch) * kIndexTopK, -1);
    std::vector<int32_t> tmp_row(kIndexTopK, -1);
    size_t staged = 0;
    uint32_t off = 0;
    for (; off < pr.cnt;) {
        LongKvBatch b(pr.p0 + off, pr.cnt - off, pr.cr);
        for (uint32_t bi = 0; bi < b.rows; ++bi) {
            make_topk_row(tmp_row, b.pos + bi, pr.cr, pr.topk_mode);
            std::memcpy(topk.data() + size_t(bi) * kIndexTopK, tmp_row.data(),
                        kIndexTopK * sizeof(int32_t));
        }
        int32_t *out = attn_idx + staged;
        if (!scratch) std::fill(out, out + size_t(b.rows) * b.stride, 0x5a5a5a5a);
        cr.stats.remap_calls++;
        cr.stats.chunks++;
        for (uint32_t bi = 0; bi < b.rows; ++bi) {
            uint32_t pos = b.pos + bi;
            const uint32_t *picks =
                reinterpret_cast<const uint32_t *>(topk.data() + size_t(bi) * kIndexTopK);
            for (uint32_t col = 0; col < b.stride; ++col) {
                int32_t index = split_kv_index(pos, col, pr.w_start, lay.win_span, pr.cr,
                                               lay.dense, picks, map, hi_idx);
                if (index == kInvalidScale) cr.producer_error = true;
                out[size_t(bi) * b.stride + col] = index < 0 ? -1 : index;
                cr.stats.map_writes++;
                cr.stats.map_write_bytes += sizeof(int32_t);
            }
        }
        staged += size_t(b.rows) * b.stride;
        off += b.rows;
    }
    // Phase 2: actual attention consumers.
    off = 0;
    staged = 0;
    while (off < pr.cnt) {
        if (stop_early && cr.rejected()) break;
        LongKvBatch b(pr.p0 + off, pr.cnt - off, pr.cr);
        for (uint32_t bi = 0; bi < b.rows; ++bi) {
            make_topk_row(tmp_row, b.pos + bi, pr.cr, pr.topk_mode);
            std::memcpy(topk.data() + size_t(bi) * kIndexTopK, tmp_row.data(),
                        kIndexTopK * sizeof(int32_t));
        }
        consume_split_rows(st, pr, b, 0, topk, bank, hi,
                           attn_idx + staged, lay, cr, oc, b.pos, stop_early);
        cr.stats.consumer_calls++;
        off += b.rows;
        staged += size_t(b.rows) * b.stride;
    }
}

void run_single_core(const LayerState &st, const PreparedRun &pr, Arm arm, CheckResult &cr) {
    (void)st;
    (void)arm;
    ProducerCache pc;
    OracleCache oc;
    uint32_t p0 = pr.p0;
    uint32_t win_count = p0 - pr.w_start + 1; // == pr.win_span for cnt==1
    uint32_t topk_n = pr.cr ? std::min<uint32_t>(uint32_t(kIndexTopK), (p0 + 1) / pr.cr) : 0u;
    std::vector<int32_t> topk_row;
    make_topk_row(topk_row, p0, pr.cr, pr.topk_mode);
    uint32_t width = win_count + topk_n;
    std::vector<uint16_t> kv(size_t(width) * kHeadDim, 0xa5a5);
    std::vector<int32_t> map(width, 0x5a5a5a5a);
    cr.stats.producer_calls++;
    cr.stats.chunks++;
    bool ok = true;
    for (uint32_t row = 0; row < width; ++row) {
        uint16_t *d = kv.data() + size_t(row) * kHeadDim;
        int32_t *out = map.data() + row;
        cr.stats.map_writes++;
        cr.stats.map_write_bytes += sizeof(int32_t);
        if (row < win_count) {
            bool row_ok = unpack_window_src(
                pr.window_tmp + size_t(row) * kWindowBytes, d);
            ok &= row_ok;
            cr.stats.window_rows++;
            cr.stats.kv_write_bytes += kHeadDim * 2u;
            *out = int32_t(row);
            continue;
        }
        uint32_t j = row - win_count;
        cr.stats.pick_rows++;
        cr.stats.kv_write_bytes += kHeadDim * 2u;
        if (j >= topk_n) {
            zero_kv_row(d);
            *out = -1;
            continue;
        }
        int32_t group = topk_row[j];
        bool gok = gather_producer(*pr.pages, pr.source, group, d, out, int32_t(row), false, pc);
        ok &= gok;
    }
    cr.producer_error |= !ok;
    cr.expected_error |= pr.window_error;
    // Consumer single-row view (Split=false, p.kv=bank, width=n=width).
    cr.rows++;
    cr.stats.consumer_rows++;
    for (uint32_t col = 0; col < width; ++col) {
        ExpectCol exp{};
        if (col < win_count) {
            uint32_t woff = col;
            exp.visible = true;
            exp.slot = int32_t(col);
            exp.words = pr.window_oracle.data() + size_t(woff) * kHeadDim;
            exp.invalid_scale = !pr.window_ok[woff];
        } else {
            uint32_t j = col - win_count;
            if (j < topk_n) {
                int32_t g = topk_row[j];
                if (g >= 0) {
                    uint32_t page = 0, prow = 0;
                    if (pr.pages->resolve(uint32_t(g), pr.source, &page, &prow)) {
                        const OracleCache::Entry &oe = oc.get(*pr.pages, page, prow);
                        exp.visible = true;
                        exp.slot = int32_t(col);
                        exp.words = oe.words.data();
                        exp.invalid_scale = !oe.ok;
                    }
                }
            }
        }
        int32_t raw = map[col];
        int32_t actual = raw;
        if (raw < -1 || raw >= int32_t(width)) {
            cr.consumer_error = true;
            cr.range_errors++;
            cr.fail("visible_reject", p0, col, raw);
            actual = -1;
        }
        const uint16_t *aw = nullptr;
        if (actual >= 0) aw = kv.data() + size_t(actual) * kHeadDim;
        verify_col(cr, p0, col, exp, actual, aw);
    }
    cr.stats.consumer_calls++;
}

struct RunResult {
    CheckResult result;
    ArmStats stats;
};

bool error_parity_ok(bool expected, bool producer, bool consumer) {
    return (producer || consumer) == expected;
}

RunResult run_arm(const LayerState &st, const PreparedRun &pr, Route route, Arm arm,
                  bool expect_fail, bool stop_early, Scratch *scratch = nullptr) {
    CheckResult cr;
    cr.arm = arm;
    cr.expect_fail = expect_fail;
    cr.stats = pr.prep;
    if (route.single) run_single_core(st, pr, arm, cr);
    else if (route.split)
        run_split_core(st, pr, route, arm, expect_fail, stop_early, cr, scratch);
    else if (route.selected)
        run_selected_core(st, pr, arm, expect_fail, stop_early, cr, scratch);
    else if (route.roll && arm == kRoll190)
        run_batch_core<190>(st, pr, route, arm, expect_fail, stop_early, cr, scratch);
    else if (route.roll)
        run_batch_core<191>(st, pr, route, arm, expect_fail, stop_early, cr, scratch);
    else
        run_batch_core<191>(st, pr, route, arm, expect_fail, stop_early, cr, scratch);
    cr.stats.visible_keys = cr.visible_keys;
    cr.stats.words_compared = cr.words_compared;
    if (arm == kOriginal || arm == kC19 || arm == kRoll191) {
        if (expect_fail) cr.ok = cr.rejected();
        else {
            bool observed = cr.producer_error || cr.consumer_error;
            bool error_ok = error_parity_ok(cr.expected_error, cr.producer_error,
                                            cr.consumer_error);
            cr.ok = cr.ok && !cr.rejected() && error_ok;
            if (!error_ok) cr.fail("failure_flag_mismatch", 0, 0, observed ? 1 : 0);
        }
    } else {
        cr.ok = cr.rejected();
    }
    RunResult r;
    r.result = cr;
    r.stats = cr.stats;
    return r;
}

ArmStats g_totals[4];
uint64_t g_checks = 0, g_fails = 0;
std::string g_roll190_first_detail;

bool record(bool pass) {
    g_checks++;
    if (!pass) g_fails++;
    return pass;
}

bool rebuild_window_oracle(const LayerState &st, PreparedRun &pr) {
    pr.window_error = false;
    for (uint32_t t = 0; t < pr.win_span; ++t) {
        pr.window_ok[t] = unpack_window_ref(st.window_tmp.data() + size_t(t) * kWindowBytes,
                                            pr.window_oracle.data() + size_t(t) * kHeadDim)
                              ? 1 : 0;
        pr.window_error |= !pr.window_ok[t];
    }
    return true;
}

bool verify_page_writes(const LayerState &st, const PreparedRun &pr, uint32_t gcount,
                        std::string &why) {
    if (!gcount) return pr.prep.page_rows_written == 0 && pr.prep.page_write_bytes == 0;
    if (pr.prep.page_rows_written != gcount ||
        pr.prep.page_write_bytes != uint64_t(gcount) * (kLatentBytes + kKeyBytes)) {
        why = "page counter mismatch";
        return false;
    }
    uint32_t gstart = st.cr == 2 ? pr.p0 / 2u : (st.cr == 1 ? pr.p0 : 0u);
    for (uint32_t j = 0; j < gcount; ++j) {
        uint32_t g = gstart + j;
        uint32_t logical = g / st.rows_per_page;
        uint32_t page = st.pages.table[logical];
        if (page >= kPageCount || !st.pages.pages[page]) {
            why = "written page not materialized";
            return false;
        }
        uint16_t lat_in[kHeadDim], key_in[128];
        uint8_t lat[kLatentBytes], key[kKeyBytes];
        bool err = false;
        group_input(g, lat_in, key_in);
        pack_latent_group(lat_in, lat, &err);
        pack_key_group(key_in, key, &err);
        if (err) return false;
        uint32_t in_page = g % st.rows_per_page;
        uint32_t row = 64u * st.source + in_page;
        if (!st.pages.pages[page]->row_written(row)) {
            why = "written row mask missing";
            return false;
        }
        const auto &pb = st.pages.pages[page]->data;
        if (std::memcmp(pb.data() + size_t(row) * kLatentBytes, lat, kLatentBytes) != 0 ||
            std::memcmp(pb.data() + kPageKeyOffset + size_t(row) * kKeyBytes, key,
                        kKeyBytes) != 0) {
            why = "page write byte mismatch";
            return false;
        }
    }
    return true;
}

struct CaseCfg {
    const char *name = "";
    uint32_t p0 = 0, cnt = 0, cr = 2, source = 0;
    bool prefill = true, distributed = false, stable = true;
    bool force_unselected = false, write_pages = true;
    TopkMode mode = TopkMode::kWide;
    bool expect_error = false;
    bool check190 = false;
    bool verbose = true;
};
struct CaseOutcome {
    bool pass = true;
    bool arm_pass[3] = {true, true, true};
    bool roll190_rejected = false;
    std::string roll190_detail;
    uint64_t words = 0, visible = 0;
};

CaseOutcome execute_prepared(const LayerState &st, const PreparedRun &pr, const CaseCfg &cfg) {
    CaseOutcome out;
    Route routes[3];
    for (uint32_t ai = 0; ai < 3; ++ai) {
        Arm arm = Arm(ai);
        routes[ai] = route_for(cfg.p0, cfg.cnt, cfg.cr, cfg.prefill, cfg.distributed, cfg.stable,
                               cfg.force_unselected, arm);
        RunResult res = run_arm(st, pr, routes[ai], arm, false, false);
        g_totals[arm] += res.stats;
        bool arm_ok = res.result.ok;
        if (res.result.expected_error != cfg.expect_error) {
            arm_ok = false;
            std::printf("  expected_error mismatch %s arm=%s exp=%d got=%d prod=%d cons=%d\n",
                        cfg.name, arm_name(arm), cfg.expect_error ? 1 : 0,
                        res.result.expected_error ? 1 : 0,
                        res.result.producer_error ? 1 : 0,
                        res.result.consumer_error ? 1 : 0);
        }
        if (!res.result.first_fail.empty()) {
            std::printf("  FAIL detail %s arm=%s %s\n", cfg.name, arm_name(arm),
                        res.result.first_fail.c_str());
        }
        if (ai == 0) {
            out.words = res.result.words_compared;
            out.visible = res.result.visible_keys;
        } else if (!cfg.expect_error &&
                   (res.result.words_compared != out.words ||
                    res.result.visible_keys != out.visible)) {
            arm_ok = false;
        }
        out.arm_pass[ai] = arm_ok;
        if (arm_ok != true) out.pass = false;
    }
    if (routes[1].split != routes[2].split || routes[1].selected != routes[2].selected ||
        routes[1].single != routes[2].single || routes[1].shared != routes[2].shared) {
        out.pass = false;
    }
    if (hash_state(st) != pr.state_hash) out.pass = false;
    if (cfg.check190) {
        Route r190 = route_for(cfg.p0, cfg.cnt, cfg.cr, cfg.prefill, cfg.distributed,
                               cfg.stable, cfg.force_unselected, kRoll190);
        if (!r190.roll) {
            out.pass = false;
        } else {
            RunResult rr = run_arm(st, pr, r190, kRoll190, true, true);
            g_totals[kRoll190] += rr.stats;
            out.roll190_rejected = rr.result.rejected();
            out.roll190_detail = rr.result.first_fail + " word_mismatch=" +
                                 std::to_string(rr.result.word_mismatch) + " rows=" +
                                 std::to_string(rr.result.rows);
            if (g_roll190_first_detail.empty()) g_roll190_first_detail = out.roll190_detail;
            if (!out.roll190_rejected) out.pass = false;
        }
    }
    if (cfg.verbose) {
        const Route &rr = routes[2];
        const char *kind = rr.single ? "single" : rr.split ? "split" :
                           rr.selected ? "selected" : rr.roll ? "roll" :
                           rr.shared ? "shared" : "batch";
        std::printf("case %-24s p0=%-7u cnt=%-4u cr=%u src=%u route=%-8s orig=%s c19=%s "
                    "r191=%s r190=%s words=%llu vis=%llu %s\n",
                    cfg.name, cfg.p0, cfg.cnt, cfg.cr, cfg.source, kind,
                    out.arm_pass[0] ? "ok" : "FAIL", out.arm_pass[1] ? "ok" : "FAIL",
                    out.arm_pass[2] ? "ok" : "FAIL",
                    cfg.check190 ? (out.roll190_rejected ? "REJECTED" : "MISSED") : "-",
                    (unsigned long long)out.words, (unsigned long long)out.visible,
                    out.pass ? "PASS" : "FAIL");
    }
    record(out.pass);
    return out;
}

CaseOutcome run_case(const CaseCfg &cfg) {
    LayerState st(cfg.cr, cfg.source, cfg.p0);
    PreparedRun pr;
    std::string why;
    if (!prepare_run(st, cfg.p0, cfg.cnt, cfg.cr, cfg.source, cfg.write_pages, cfg.mode, pr)) {
        CaseOutcome out;
        out.pass = false;
        record(false);
        std::printf("case %-24s prepare FAILED\n", cfg.name);
        return out;
    }
    if (cfg.write_pages && pr.prep.page_groups) {
        if (!verify_page_writes(st, pr, pr.prep.page_groups, why)) {
            record(false);
            CaseOutcome out;
            out.pass = false;
            std::printf("case %-24s page_write verification FAILED: %s\n", cfg.name,
                        why.c_str());
            return out;
        }
    }
    return execute_prepared(st, pr, cfg);
}

bool roll190_fails(uint32_t p0, uint32_t cnt, uint32_t cr) {
    if (cnt <= 1) return false;
    for (uint32_t off = 0; off < cnt;) {
        LongKvBatch b(p0 + off, cnt - off, cr);
        if (b.span > 190) return true;
        off += b.rows;
    }
    return false;
}

bool ring_ok(const LayerState &st) {
    uint32_t start = st.tokens > kWindow ? st.tokens - kWindow : 0;
    for (uint32_t pos = start; pos < st.tokens; ++pos) {
        auto p = packed_at(pos);
        if (std::memcmp(st.ring.data() + size_t(pos % kWindow) * kWindowBytes, p.data(),
                        kWindowBytes) != 0)
            return false;
    }
    return true;
}

bool used_pages_present(const LayerState &st) {
    uint32_t used = (st.tokens + kWindow - 1u) / kWindow;
    for (uint32_t lp = 0; lp < used && lp < kPageStride; ++lp) {
        if (!st.pages.page_present(lp)) return false;
        if (st.pages.table[lp] >= kPageCount) return false;
    }
    uint64_t groups = st.cr == 2 ? st.tokens / 2u : (st.cr == 1 ? st.tokens : 0u);
    if (groups) {
        uint32_t last = uint32_t((groups - 1) / st.rows_per_page);
        for (uint32_t lp = st.history_pages; lp <= last && lp < kPageStride; ++lp) {
            if (!st.pages.page_present(lp)) return false;
            uint32_t page = st.pages.table[lp];
            if (page >= kPageCount || !st.pages.pages[page]) return false;
        }
    }
    return true;
}

bool state_continuation_ok(const LayerState &st) {
    bool pair_ok = st.cr != 2 || st.pair_pending == ((st.tokens & 1u) != 0);
    uint64_t want_groups = st.cr == 2 ? st.tokens / 2u : (st.cr == 1 ? st.tokens : 0u);
    return ring_ok(st) && pair_ok && st.groups_ever == want_groups && used_pages_present(st);
}

void fill_page_synth(PageStore &pg, uint32_t page) {
    pg.materialize(page);
    auto &pb = *pg.pages[page];
    for (uint32_t r = 0; r < 320; ++r) {
        pg.generate_latent(page, r, pb.data.data() + size_t(r) * kLatentBytes);
        pb.mark_written(r);
    }
}

bool topk_uses_page(uint32_t p0, uint32_t cnt, uint32_t cr, TopkMode mode, uint32_t page,
                    uint32_t rows_per_page) {
    std::vector<int32_t> row;
    for (uint32_t i = 0; i < cnt; ++i) {
        make_topk_row(row, p0 + i, cr, mode);
        for (int32_t g : row) {
            if (g >= 0 && uint32_t(g) / rows_per_page == page) return true;
        }
    }
    return false;
}

bool test_codec() {
    bool ok = true;
    bool ok_win = true, ok_lat = true, ok_raw = true, ok_page = true;
    uint64_t pairs = 0, finite = 0;
    for (unsigned code = 0; code < 256; ++code) {
        for (unsigned sc = 0; sc < 256; ++sc) {
            uint8_t row[kWindowBytes];
            std::fill_n(row, 512, uint8_t(code));
            std::fill_n(row + 512, 16, uint8_t(sc));
            uint16_t a[kHeadDim], b[kHeadDim];
            bool oa = unpack_window_src(row, a);
            bool ob = unpack_window_ref(row, b);
            if (oa != ob || std::memcmp(a, b, sizeof(a)) != 0) ok_win = false;
            if (std::isfinite(fp8_src(code) * e8m0_src(uint8_t(sc))) != oa) ok_win = false;
            pairs++;
            if (oa) finite++;
        }
    }
    uint8_t z[kWindowBytes]{};
    for (unsigned g = 0; g < 16; ++g) z[512 + g] = 127;
    for (unsigned k = 0; k < 32; ++k) {
        z[2 * k] = 0x00;
        z[2 * k + 1] = 0x80;
    }
    uint16_t dz[kHeadDim];
    if (!unpack_window_src(z, dz)) ok_win = false;
    for (unsigned k = 0; k < 32; ++k)
        if (dz[2 * k] != 0x0000 || dz[2 * k + 1] != 0x8000) ok_win = false;
    for (unsigned k = 0; k < 32; ++k) {
        z[2 * k] = 0x80;
        z[2 * k + 1] = 0x00;
    }
    if (!unpack_window_src(z, dz)) ok_win = false;
    for (unsigned k = 0; k < 32; ++k)
        if (dz[2 * k] != 0x8000 || dz[2 * k + 1] != 0x0000) ok_win = false;
    z[512] = 255;
    z[0] = 0;
    if (unpack_window_src(z, dz)) ok_win = false;
    z[512] = 127;
    z[0] = 0x7f;
    if (unpack_window_src(z, dz)) ok_win = false;
    // Latent exhaustive pairs (all scale codes x all byte patterns) + signed zero.
    uint64_t lat_rows = 0;
    for (unsigned code = 0; code < 256; ++code) {
        for (unsigned byte = 0; byte < 256; ++byte) {
            uint8_t lat[kLatentBytes];
            std::fill_n(lat, 256, uint8_t(byte));
            std::fill_n(lat + 256, 32, uint8_t(code));
            uint16_t a[kHeadDim], b[kHeadDim];
            bool oa = unpack_latent_src(lat, a);
            bool ob = unpack_latent_ref(lat, b);
            if (oa != ob || std::memcmp(a, b, sizeof(a)) != 0) ok_lat = false;
            lat_rows++;
        }
    }
    uint8_t lz[kLatentBytes]{};
    lz[0] = 0x80; // low nibble +0, high nibble -0
    std::fill_n(lz + 256, 32, uint8_t(1));
    if (!unpack_latent_src(lz, dz)) ok_lat = false;
    if (dz[0] != 0x0000 || dz[1] != 0x8000) ok_lat = false;
    // All 65536 raw BF16 words through 191-row wrap maps.
    std::vector<uint16_t> raw(size_t(128) * kHeadDim);
    for (uint32_t w = 0; w < 65536; ++w) raw[w] = uint16_t(w);
    for (uint32_t base : {1921u, 1984u, 2101u}) {
        std::vector<uint16_t> bank(size_t(kRollKvRows) * kHeadDim, 0xdead);
        std::vector<uint16_t> orig(size_t(128) * kHeadDim);
        for (uint32_t i = 0; i < 128; ++i) {
            uint32_t abs = base + i, slot = abs % kRollKvRows;
            std::memcpy(bank.data() + size_t(slot) * kHeadDim,
                        raw.data() + size_t(i) * kHeadDim, kHeadDim * 2u);
            std::memcpy(orig.data() + size_t(i) * kHeadDim,
                        raw.data() + size_t(i) * kHeadDim, kHeadDim * 2u);
        }
        for (uint32_t qrow = 0; qrow < 64; ++qrow) {
            uint32_t qpos = base + 64 - 1 + qrow, win_start = qpos - 127;
            for (uint32_t col = 0; col < 128; ++col) {
                int32_t oidx = int32_t(col + win_start - base);
                if (oidx < 0 || oidx >= 128) continue;
                uint32_t ridx = (win_start + col) % kRollKvRows;
                if (std::memcmp(bank.data() + size_t(ridx) * kHeadDim,
                                orig.data() + size_t(oidx) * kHeadDim, kHeadDim * 2u) != 0)
                    ok_raw = false;
            }
        }
    }
    // Page pack/write/read smoke with signed-zero input.
    PageStore ps;
    ps.set_history_pages(1);
    uint16_t lat_in[kHeadDim], key_in[128];
    uint8_t lat[kLatentBytes], key[kKeyBytes];
    group_input(0, lat_in, key_in);
    bool perr = false;
    pack_latent_group(lat_in, lat, &perr);
    pack_key_group(key_in, key, &perr);
    if (perr) ok_page = false;
    ps.write_packed_row(0, 0, 64, 0, lat, key);
    uint8_t got[kLatentBytes];
    ps.latent_bytes(0, 0, got);
    if (std::memcmp(got, lat, kLatentBytes) != 0 || ps.written_rows != 1 ||
        ps.written_bytes != kLatentBytes + kKeyBytes)
        ok_page = false;
    uint16_t out[kHeadDim];
    if (!unpack_latent_ref(got, out)) ok_page = false;
    ok = ok_win && ok_lat && ok_raw && ok_page;
    if (!ok) std::printf("codec_stage win=%d lat=%d raw=%d page=%d\n", ok_win ? 1 : 0,
                         ok_lat ? 1 : 0, ok_raw ? 1 : 0, ok_page ? 1 : 0);
    std::printf("codec win_pairs=%llu finite=%llu lat_rows=%llu signed_zero=ok all_raw_bf16=65536 "
                "page_write=ok ok=%d %s\n",
                (unsigned long long)pairs, (unsigned long long)finite,
                (unsigned long long)lat_rows, ok ? 1 : 0, ok ? "PASS" : "FAIL");
    return record(ok);
}

bool test_small_cases() {
    bool all = true;
    auto run = [&](const CaseCfg &cfg) { all &= run_case(cfg).pass; };
    run({"p0_c129", 0, 129, 2, 0, true, false, true, true, true, TopkMode::kWide, false,
         false, false});
    run({"p127_c129_cr0", 127, 129, 0, 0, true, false, true, true, true, TopkMode::kWide,
         false, true, true});
    run({"p127_c129_cr2", 127, 129, 2, 0, true, false, true, true, true, TopkMode::kWide,
         false, roll190_fails(127, 129, 2), true});
    run({"p128_c129_cr2", 128, 129, 2, 0, true, false, true, true, true, TopkMode::kWide,
         false, roll190_fails(128, 129, 2), true});
    run({"p191_c129_cr2", 191, 129, 2, 0, true, false, true, true, true, TopkMode::kWide,
         false, roll190_fails(191, 129, 2), true});
    run({"p191_c64_cr1", 191, 64, 1, 3, true, false, true, true, true, TopkMode::kWide,
         false, roll190_fails(191, 64, 1), true});
    run({"p128_c129_cr0", 128, 129, 0, 0, true, false, true, true, true, TopkMode::kWide,
         false, roll190_fails(128, 129, 0), true});
    run({"p191_c129_cr0", 191, 129, 0, 0, true, false, true, true, true, TopkMode::kWide,
         false, roll190_fails(191, 129, 0), true});
    for (uint32_t cnt : {1u, 2u, 31u, 32u, 33u, 48u, 63u, 64u, 65u, 97u, 113u, 129u, 200u}) {
        char *name = static_cast<char *>(std::malloc(32));
        std::snprintf(name, 32, "tail_c%u", cnt);
        CaseCfg cfg{name, 2048, cnt, 2, 0, true, false, true, true, true, TopkMode::kWide,
                    false, roll190_fails(2048, cnt, 2), true};
        run(cfg);
        std::free(name);
    }
    run({"selected_cr2", 400000, 8, 2, 0, true, false, true, false, true, TopkMode::kWide,
         false, false, true});
    run({"selected_cr1", 400000, 8, 1, 3, true, false, true, false, true, TopkMode::kWide,
         false, false, true});
    run({"split_r2_405504", 405504, 1024, 2, 0, true, false, true, false, true,
         TopkMode::kWide, false, false, true});
    run({"roll_r2_405504", 405504, 1024, 2, 0, true, true, true, false, true,
         TopkMode::kWide, false, true, true});
    run({"roll_r2_p409536", 409536, 64, 2, 0, true, true, true, true, true,
         TopkMode::kWide, false, true, true});
    run({"roll_r1_p409536", 409536, 64, 1, 3, true, false, true, true, true,
         TopkMode::kWide, false, true, true});
    run({"single_p127", 127, 1, 2, 0, true, false, true, false, true, TopkMode::kWide,
         false, false, true});
    run({"single_p128", 128, 1, 2, 0, true, false, true, false, true, TopkMode::kWide,
         false, false, true});
    run({"single_p191", 191, 1, 2, 0, true, false, true, false, true, TopkMode::kWide,
         false, false, true});
    run({"single_p409599_r2", 409599, 1, 2, 0, true, false, true, false, true,
         TopkMode::kWide, false, false, true});
    run({"single_p409599_r1", 409599, 1, 1, 3, true, false, true, false, true,
         TopkMode::kWide, false, false, true});
    return all;
}

bool test_faults() {
    bool all = true;
    auto run_window_fault = [&](const char *name, uint32_t bad_pos, uint32_t byte,
                                uint8_t value) {
        LayerState st(2, 0, 2048);
        PreparedRun pr;
        bool ok = prepare_run(st, 2048, 128, 2, 0, true, TopkMode::kWide, pr);
        std::string why;
        ok &= verify_page_writes(st, pr, pr.prep.page_groups, why);
        if (bad_pos < pr.w_start || bad_pos >= pr.w_start + pr.win_span) ok = false;
        else {
            uint32_t off = bad_pos - pr.w_start;
            st.window_tmp[size_t(off) * kWindowBytes + byte] = value;
            rebuild_window_oracle(st, pr);
        }
        CaseCfg cfg{name, 2048, 128, 2, 0, true, false, true, true, true, TopkMode::kWide,
                    true, false, true};
        CaseOutcome out = execute_prepared(st, pr, cfg);
        all &= out.pass && ok;
        record(ok);
    };
    run_window_fault("fault_win_new_s255", 2048 + 70, 512, 255);
    run_window_fault("fault_win_new_fp8nan", 2048 + 70, 0, 0x7f);
    run_window_fault("fault_win_halo_s255", 2048 - 120, 512, 255);
    // Batch latent scale 0 on picked group 0.
    {
        LayerState st(2, 0, 191);
        PreparedRun pr;
        bool ok = prepare_run(st, 191, 64, 2, 0, true, TopkMode::kWide, pr);
        std::string why;
        ok &= verify_page_writes(st, pr, pr.prep.page_groups, why);
        fill_page_synth(st.pages, 0);
        std::memset(st.pages.pages[0]->data.data(), 0, kLatentBytes);
        st.pages.table[0] = 0;
        pr.state_hash = hash_state(st);
        CaseCfg cfg{"fault_latent_batch_s0", 191, 64, 2, 0, true, false, true, true, true,
                    TopkMode::kFaultFirst0, true, false, true};
        CaseOutcome out = execute_prepared(st, pr, cfg);
        all &= out.pass && ok;
        record(ok);
    }
    // Split selected latent fault (last completed group is picked by last row).
    {
        LayerState st(2, 0, 330000);
        PreparedRun pr;
        bool ok = prepare_run(st, 330000, 1024, 2, 0, true, TopkMode::kWide, pr);
        std::string why;
        ok &= verify_page_writes(st, pr, pr.prep.page_groups, why);
        uint32_t last_g = (330000u + 1024u) / 2u - 1u;
        uint32_t logical = last_g / 64u, inpage = last_g % 64u;
        uint32_t page = st.pages.table[logical];
        if (page >= kPageCount || !st.pages.pages[page]) ok = false;
        else {
            uint8_t *lat = st.pages.pages[page]->data.data() + size_t(inpage) * kLatentBytes;
            std::fill_n(lat + 256, 32, uint8_t(0));
        }
        pr.state_hash = hash_state(st);
        CaseCfg cfg{"fault_split_selected", 330000, 1024, 2, 0, true, false, true, false,
                    true, TopkMode::kWide, true, false, true};
        CaseOutcome out = execute_prepared(st, pr, cfg);
        all &= out.pass && ok;
        record(ok);
    }
    // Split deferred latent fault in an unselected dense group.
    {
        LayerState st(2, 0, 330000);
        PreparedRun pr;
        bool ok = prepare_run(st, 330000, 1024, 2, 0, true, TopkMode::kWide, pr);
        std::string why;
        ok &= verify_page_writes(st, pr, pr.prep.page_groups, why);
        constexpr uint32_t unused_g = 100000u;
        uint32_t logical = unused_g / 64u, inpage = unused_g % 64u;
        fill_page_synth(st.pages, logical);
        std::fill_n(st.pages.pages[logical]->data.data() + size_t(inpage) * kLatentBytes + 256,
                    32, uint8_t(0));
        st.pages.table[logical] = logical;
        ok &= !topk_uses_page(330000, 1024, 2, TopkMode::kWide, logical, 64);
        pr.state_hash = hash_state(st);
        CaseCfg cfg{"fault_split_unselected", 330000, 1024, 2, 0, true, false, true, false,
                    true, TopkMode::kWide, false, false, true};
        CaseOutcome out = execute_prepared(st, pr, cfg);
        all &= out.pass && ok;
        record(ok);
    }
    return all;
}

bool test_missing_page_and_map() {
    bool all = true;
    // Direct missing-page/latent boundary tests.
    {
        PageStore ps;
        ps.table[8191] = 8191;
        ProducerCache pc;
        uint16_t d[kHeadDim];
        int32_t out = 99;
        bool ok = gather_producer(ps, 0, int32_t(8191 * 64 + 63), d, &out, 77, false, pc);
        if (!ok || out != 77) all = false;
        uint32_t page = 0, row = 0;
        if (!ps.resolve(8191 * 64 + 63, 0, &page, &row) || page != 8191 || row != 63)
            all = false;
        ok = gather_producer(ps, 0, int32_t(8192 * 64), d, &out, 77, false, pc);
        for (unsigned i = 0; i < kHeadDim; ++i)
            if (d[i] != 0) all = false;
        if (!ok || out != -1) all = false;
        out = 123;
        ok = gather_producer(ps, 3, int32_t(8191 * 128 + 127), d, &out, 123, false, pc);
        if (!ok || out != 123) all = false;
        ok = gather_producer(ps, 3, int32_t(8192 * 128), d, &out, 456, false, pc);
        if (!ok || out != -1) all = false;
        std::printf("page_map_boundaries logical=8191/8192 ok=%d %s\n", all ? 1 : 0,
                    all ? "PASS" : "FAIL");
        record(all);
    }
    // Index map boundaries.
    {
        bool ok = true;
        int32_t unpacked[10] = {0, 1, 2, 3, 4, 5, 6, -2, -1, 9};
        uint32_t picks[5] = {0, 1, 2, 3, 4};
        if (shared_kv_index(127, 0, 0, 5, 1, picks, unpacked) != 0) ok = false;
        if (shared_kv_index(127, 127, 0, 5, 1, picks, unpacked) != 127) ok = false;
        if (shared_kv_index(127, 128, 0, 5, 1, picks, unpacked) != 5) ok = false;
        if (shared_kv_index(127, 128 + 3, 0, 5, 1, picks, unpacked) != -1) ok = false;
        int32_t hi_map[2] = {-1, 4};
        if (split_kv_index(191, 128, 64, 5, 2, 3, picks, unpacked, hi_map) != 5) ok = false;
        if (split_kv_index(191, 128 + 2, 64, 5, 2, 3, picks, unpacked, hi_map) != -2)
            ok = false;
        if (split_kv_index(191, 128 + 3, 64, 5, 2, 3, picks, unpacked, hi_map) != -1)
            ok = false;
        if (split_kv_index(191, 128 + 4, 64, 5, 2, 3, picks, unpacked, hi_map) != 4)
            ok = false;
        std::printf("map_boundaries shared=ok split=ok %s\n", ok ? "PASS" : "FAIL");
        all &= ok;
        record(ok);
    }
    // Hand-built actual consumer view: valid, extra-read, invalid index, overwritten word, alias.
    {
        LayerState st(0, 0, 0);
        PreparedRun pr;
        bool ok = prepare_run(st, 0, 2, 0, 0, false, TopkMode::kWide, pr);
        LongKvBatch b(0, 2, 0);
        std::vector<uint16_t> kv(size_t(2) * kHeadDim, 0);
        std::memcpy(kv.data(), pr.window_oracle.data(), 2 * kHeadDim * sizeof(uint16_t));
        std::vector<int32_t> idx = {0, -1, 0, 1};
        OracleCache oc;
        auto run_consumer = [&](const std::vector<int32_t> &ix, const std::vector<uint16_t> &kvbuf,
                                CheckResult &cr) {
            cr = CheckResult{};
            CheckResult dummy;
            (void)dummy;
            consume_batch_rows(st, pr, b, 0, {}, kvbuf.data(), ix.data(), 2, false, 0, cr, oc,
                               0, false);
        };
        CheckResult good;
        run_consumer(idx, kv, good);
        bool view_ok = !good.rejected() && !good.consumer_error && good.visible_keys == 3 &&
                       good.words_compared == 3 * kHeadDim;
        // extra read at row0 masked padding col1 -> slot0
        std::vector<int32_t> extra = idx;
        extra[1] = 0;
        CheckResult cr_extra;
        run_consumer(extra, kv, cr_extra);
        bool extra_rejected = cr_extra.rejected() && cr_extra.extra_reads > 0;
        // invalid raw index -2
        std::vector<int32_t> badidx = idx;
        badidx[0] = -2;
        CheckResult cr_bad;
        run_consumer(badidx, kv, cr_bad);
        bool bad_rejected = cr_bad.rejected() && cr_bad.consumer_error && cr_bad.range_errors > 0;
        // overwritten BF16 word
        std::vector<uint16_t> corrupt = kv;
        corrupt[0] ^= 1u;
        CheckResult cr_corrupt;
        run_consumer(idx, corrupt, cr_corrupt);
        bool corrupt_rejected = cr_corrupt.rejected() && cr_corrupt.word_mismatch > 0;
        // aliased index scratch inside the KV row
        std::vector<uint16_t> shared = kv;
        const int32_t *alias_idx = reinterpret_cast<const int32_t *>(shared.data());
        CheckResult cr_alias;
        consume_batch_rows(st, pr, b, 0, {}, shared.data(), alias_idx, 2, false, 0, cr_alias, oc,
                           0, false);
        bool alias_rejected = cr_alias.rejected();
        bool all_local = ok && view_ok && extra_rejected && bad_rejected && corrupt_rejected &&
                         alias_rejected;
        all &= all_local;
        record(all_local);
        // Missed-failure-flag negative control: expected error with no flag must fail parity.
        bool missed_rejected = !error_parity_ok(true, false, false);
        all &= record(missed_rejected);
        std::printf("consumer_boundaries good=%d extra=%d badidx=%d corrupt=%d alias=%d "
                    "missed_flag=%d %s\n",
                    view_ok ? 1 : 0, extra_rejected ? 1 : 0, bad_rejected ? 1 : 0,
                    corrupt_rejected ? 1 : 0, alias_rejected ? 1 : 0,
                    missed_rejected ? 1 : 0,
                    (all_local && missed_rejected) ? "PASS" : "FAIL");
    }
    // Missing first page mutation, restore with fresh bytes, and split missing page.
    {
        LayerState st(2, 0, 127);
        PreparedRun pr;
        bool ok = prepare_run(st, 127, 129, 2, 0, true, TopkMode::kWide, pr);
        std::string why;
        ok &= verify_page_writes(st, pr, pr.prep.page_groups, why);
        st.pages.table[0] = UINT32_MAX;
        pr.state_hash = hash_state(st);
        ProducerCache pc;
        uint16_t d[kHeadDim];
        int32_t out = 123;
        bool miss_ok = gather_producer(st.pages, 0, 0, d, &out, 55, false, pc);
        for (unsigned i = 0; i < kHeadDim; ++i)
            if (d[i] != 0) miss_ok = false;
        if (!miss_ok || out != -1) ok = false;
        CaseCfg cfg{"missing_first_page", 127, 129, 2, 0, true, false, true, true, true,
                    TopkMode::kWide, false, false, true};
        CaseOutcome o1 = execute_prepared(st, pr, cfg);
        ok &= o1.pass;
        // Restore first page with newly packed group 0: the next read must see fresh bytes.
        uint16_t lat_in[kHeadDim], key_in[128];
        uint8_t lat[kLatentBytes], key[kKeyBytes];
        bool perr = false;
        group_input(0, lat_in, key_in);
        pack_latent_group(lat_in, lat, &perr);
        pack_key_group(key_in, key, &perr);
        if (perr) ok = false;
        st.pages.write_packed_row(0, 0, 64, 0, lat, key);
        st.pages.table[0] = 0;
        pr.state_hash = hash_state(st);
        CaseOutcome o2 = execute_prepared(st, pr, cfg);
        ok &= o2.pass;
        all &= ok;
        record(ok);
    }
    {
        LayerState st(2, 0, 330000);
        PreparedRun pr;
        bool ok = prepare_run(st, 330000, 1024, 2, 0, true, TopkMode::kWide, pr);
        std::string why;
        ok &= verify_page_writes(st, pr, pr.prep.page_groups, why);
        st.pages.table[0] = UINT32_MAX;
        pr.state_hash = hash_state(st);
        CaseCfg cfg{"split_missing_page0", 330000, 1024, 2, 0, true, false, true, false, true,
                    TopkMode::kWide, false, false, true};
        CaseOutcome out = execute_prepared(st, pr, cfg);
        all &= ok && out.pass;
        record(ok && out.pass);
    }
    return all;
}

bool test_route_sequences() {
    bool all = true;
    // Selected -> unselected -> selected, cnt=64 so the unselected roll span is 191.
    {
        LayerState st(2, 0, 400000);
        for (unsigned step = 0; step < 3; ++step) {
            uint32_t p0 = 400000 + 64 * step;
            bool selected_call = (step != 1);
            PreparedRun pr;
            bool ok = prepare_run(st, p0, 64, 2, 0, true, TopkMode::kWide, pr);
            std::string why;
            ok &= verify_page_writes(st, pr, pr.prep.page_groups, why);
            CaseCfg cfg{selected_call ? "seq_selected" : "seq_unselected", p0, 64, 2, 0, false,
                        false, selected_call, false, true, TopkMode::kWide, false,
                        !selected_call, true};
            CaseOutcome out = execute_prepared(st, pr, cfg);
            ok &= out.pass && (!cfg.check190 || out.roll190_rejected);
            ok &= state_continuation_ok(st);
            all &= ok;
            record(ok);
        }
    }
    // Split ratio-2 call followed by ordinary ratio-1 rolling call.
    {
        LayerState st2(2, 0, 405504);
        PreparedRun pr2;
        bool ok = prepare_run(st2, 405504, 1024, 2, 0, true, TopkMode::kWide, pr2);
        std::string why;
        ok &= verify_page_writes(st2, pr2, pr2.prep.page_groups, why);
        CaseCfg cfg2{"seq_split_r2", 405504, 1024, 2, 0, true, false, true, false, true,
                     TopkMode::kWide, false, false, true};
        CaseOutcome o2 = execute_prepared(st2, pr2, cfg2);
        ok &= o2.pass && state_continuation_ok(st2);

        LayerState st1(1, 3, 405504);
        PreparedRun pr1;
        ok &= prepare_run(st1, 405504, 1024, 1, 3, true, TopkMode::kWide, pr1);
        ok &= verify_page_writes(st1, pr1, pr1.prep.page_groups, why);
        CaseCfg cfg1{"seq_ordinary_r1", 405504, 1024, 1, 3, true, false, true, false, true,
                     TopkMode::kWide, false, true, true};
        CaseOutcome o1 = execute_prepared(st1, pr1, cfg1);
        ok &= o1.pass && o1.roll190_rejected && state_continuation_ok(st1);
        all &= ok;
        record(ok);
    }
    // Split-eligible ratio-2 tiles also cover split->ordinary across layers.
    return all;
}

bool test_shared_route_transitions() {
    bool all = true;
    for (uint32_t ai = 0; ai < 3; ++ai) {
        Arm arm = Arm(ai);
        Scratch sc;
        bool ok_split = true;
        // Split ratio-2 call, then ordinary ratio-1 call on the same scratch
        // (tmp_bf16 hi/idx_hi and attn_idx_batch are reused across routes).
        LayerState st2(2, 0, 405504);
        PreparedRun pr2;
        bool ok = prepare_run(st2, 405504, 1024, 2, 0, true, TopkMode::kWide, pr2);
        Route r2 = route_for(405504, 1024, 2, true, false, true, false, arm);
        RunResult res2 = run_arm(st2, pr2, r2, arm, false, false, &sc);
        g_totals[arm] += res2.stats;
        ok_split &= ok && res2.result.ok && hash_state(st2) == pr2.state_hash;
        if (!res2.result.ok) {
            std::printf("  shared split call arm=%s fail=%s rej=%d km=%llu wm=%llu er=%d\n",
                        arm_name(arm), res2.result.first_fail.c_str(), res2.result.rejected(),
                        (unsigned long long)res2.result.key_mismatch,
                        (unsigned long long)res2.result.word_mismatch,
                        res2.result.range_errors ? 1 : 0);
        }

        LayerState st1(1, 3, 405504);
        PreparedRun pr1;
        ok_split &= prepare_run(st1, 405504, 1024, 1, 3, true, TopkMode::kWide, pr1);
        Route r1 = route_for(405504, 1024, 1, true, false, true, false, arm);
        RunResult res1 = run_arm(st1, pr1, r1, arm, false, false, &sc);
        g_totals[arm] += res1.stats;
        ok_split &= res1.result.ok && hash_state(st1) == pr1.state_hash;
        if (!res1.result.ok) {
            std::printf("  shared ordinary call arm=%s fail=%s rej=%d km=%llu wm=%llu er=%d\n",
                        arm_name(arm), res1.result.first_fail.c_str(), res1.result.rejected(),
                        (unsigned long long)res1.result.key_mismatch,
                        (unsigned long long)res1.result.word_mismatch,
                        res1.result.range_errors ? 1 : 0);
        }
        ok_split &= route_for(405504, 1024, 2, true, false, true, false, kRoll191).split;
        if (arm == kRoll191) ok_split &= r1.roll && res1.result.visible_keys > 0;

        // Selected -> unselected -> selected on the same scratch buffers.
        LayerState st(2, 0, 400000);
        bool ok_sel = true;
        for (unsigned step = 0; step < 3; ++step) {
            uint32_t p0 = 400000 + 64 * step;
            bool sel = step != 1;
            PreparedRun pr;
            ok_sel &= prepare_run(st, p0, 64, 2, 0, true, TopkMode::kWide, pr);
            Route r = route_for(p0, 64, 2, false, false, sel, false, arm);
            RunResult res = run_arm(st, pr, r, arm, false, false, &sc);
            g_totals[arm] += res.stats;
            if (!res.result.ok) {
                std::printf("  shared selected step=%u arm=%s fail=%s expected=%d prod=%d cons=%d\n",
                            step, arm_name(arm), res.result.first_fail.c_str(),
                            res.result.expected_error ? 1 : 0,
                            res.result.producer_error ? 1 : 0,
                            res.result.consumer_error ? 1 : 0);
            }
            ok_sel &= res.result.ok && state_continuation_ok(st) &&
                      hash_state(st) == pr.state_hash;
            ok_sel &= r.selected == sel;
        }
        std::printf("shared_routes arm=%-8s split_ordinary=%d selected_unselected=%d %s\n",
                    arm_name(arm), ok_split ? 1 : 0, ok_sel ? 1 : 0,
                    (ok_split && ok_sel) ? "PASS" : "FAIL");
        all &= ok_split && ok_sel;
        record(ok_split && ok_sel);
    }
    return all;
}

bool test_tiles_and_decode() {
    bool all = true;
    auto run_decode_steps = [&](LayerState &st, uint32_t cr, uint32_t source,
                                const char *label) {
        bool ok = true;
        uint64_t expected_groups = st.groups_ever;
        for (unsigned step = 0; step < 8; ++step) {
            uint32_t p0 = 409600 + step;
            PreparedRun pr;
            ok &= prepare_run(st, p0, 1, cr, source, true, TopkMode::kWide, pr);
            std::string why;
            ok &= verify_page_writes(st, pr, pr.prep.page_groups, why);
            CaseCfg cfg{"decode_step", p0, 1, cr, source, false, false, true, false, true,
                        TopkMode::kWide, false, false, false};
            CaseOutcome out = execute_prepared(st, pr, cfg);
            ok &= out.pass;
            expected_groups += pr.prep.page_groups;
            ok &= st.groups_ever == expected_groups;
            ok &= state_continuation_ok(st);
            if (step == 0 || step == 1 || step == 7) {
                std::printf("decode %s cr=%u src=%u steps=%u p=%-7u ring=%d pair=%d groups=%llu "
                            "page_rows=%llu state_hash=%016llx %s\n",
                            label, cr, source, step + 1, p0, ring_ok(st) ? 1 : 0,
                            (cr != 2 || st.pair_pending == ((st.tokens & 1u) != 0)) ? 1 : 0,
                            (unsigned long long)st.groups_ever,
                            (unsigned long long)st.page_rows_ever,
                            (unsigned long long)hash_state(st), ok ? "PASS" : "FAIL");
            }
            record(ok);
        }
        return ok;
    };
    auto run_tile_pair = [&](const char *label, uint32_t cr, uint32_t source, bool distributed,
                             bool check190) {
        LayerState st(cr, source, 401408);
        bool ok = true;
        for (unsigned tile = 0; tile < 2; ++tile) {
            uint32_t p0 = 401408 + 4096 * tile;
            PreparedRun pr;
            ok &= prepare_run(st, p0, 4096, cr, source, true, TopkMode::kWide, pr);
            std::string why;
            ok &= verify_page_writes(st, pr, pr.prep.page_groups, why);
            char name[64];
            std::snprintf(name, sizeof(name), "%s_tile%u", label, tile + 1);
            CaseCfg cfg{name, p0, 4096, cr, source, true, distributed, true, false, true,
                        TopkMode::kWide, false, check190, true};
            CaseOutcome out = execute_prepared(st, pr, cfg);
            ok &= out.pass && (!check190 || out.roll190_rejected);
            ok &= state_continuation_ok(st);
            all &= ok;
            record(ok);
        }
        std::printf("tile_pair %s cr=%u src=%u dist=%d tile_last_p=409599 ok=%d state_hash=%016llx\n",
                    label, cr, source, distributed ? 1 : 0, ok ? 1 : 0,
                    (unsigned long long)hash_state(st));
        all &= run_decode_steps(st, cr, source, label);
    };
    run_tile_pair("split_r2", 2, 0, false, false);
    run_tile_pair("roll_r1", 1, 3, false, true);
    run_tile_pair("roll_r2_dist", 2, 0, true, true);
    // Batch decode step shapes 2 and 8, selected and forced-unselected, at 409600.
    for (uint32_t rows : {2u, 8u}) {
        for (bool stable : {true, false}) {
            LayerState st(1, 3, 409600);
            PreparedRun pr;
            bool ok = prepare_run(st, 409600, rows, 1, 3, true, TopkMode::kWide, pr);
            std::string why;
            ok &= verify_page_writes(st, pr, pr.prep.page_groups, why);
            CaseCfg cfg{stable ? "batch_decode_sel" : "batch_decode_unsel", 409600, rows, 1, 3,
                        false, false, stable, false, true, TopkMode::kWide, false, false, true};
            CaseOutcome out = execute_prepared(st, pr, cfg);
            ok &= out.pass && state_continuation_ok(st);
            all &= ok;
            record(ok);
        }
    }
    return all;
}

} // namespace

int main() {
    std::printf("D252 C20 rolling prefill downstream CPU consumer fixture\n");
    bool all = true;
    all &= test_codec();
    all &= test_small_cases();
    all &= test_faults();
    all &= test_missing_page_and_map();
    all &= test_route_sequences();
    all &= test_shared_route_transitions();
    all &= test_tiles_and_decode();
    for (uint32_t a = 0; a < 4; ++a) {
        const ArmStats &s = g_totals[a];
        std::printf("traffic arm=%s kernel_calls=%llu win_build=%llu ring=%llu pack=%llu "
                    "producer=%llu remap=%llu consumer=%llu win_rows=%llu pick_rows=%llu "
                    "kv_write_bytes=%llu map_writes=%llu map_write_bytes=%llu page_groups=%llu "
                    "page_rows=%llu page_write_bytes=%llu rows=%llu visible_keys=%llu "
                    "words_compared=%llu\n",
                    arm_name(Arm(a)), (unsigned long long)s.kernel_calls(),
                    (unsigned long long)s.window_build_calls,
                    (unsigned long long)s.ring_update_calls,
                    (unsigned long long)s.pack_calls, (unsigned long long)s.producer_calls,
                    (unsigned long long)s.remap_calls, (unsigned long long)s.consumer_calls,
                    (unsigned long long)s.window_rows, (unsigned long long)s.pick_rows,
                    (unsigned long long)s.kv_write_bytes, (unsigned long long)s.map_writes,
                    (unsigned long long)s.map_write_bytes, (unsigned long long)s.page_groups,
                    (unsigned long long)s.page_rows_written,
                    (unsigned long long)s.page_write_bytes,
                    (unsigned long long)s.consumer_rows,
                    (unsigned long long)s.visible_keys,
                    (unsigned long long)s.words_compared);
    }
    std::printf("roll190_first_reject=%s\n",
                g_roll190_first_detail.empty() ? "none" : g_roll190_first_detail.c_str());
    std::printf("device_time=unknown_host_only_no_device_claim\n");
    std::printf("RESULT checks=%llu fails=%llu %s\n", (unsigned long long)g_checks,
                (unsigned long long)g_fails, (all && g_fails == 0) ? "PASS" : "FAIL");
    return (all && g_fails == 0) ? 0 : 1;
}
