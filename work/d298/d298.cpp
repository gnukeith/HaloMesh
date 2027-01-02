// D298: independent CPU oracle for first stale physical cache offset read.
// Source mirror of pinned C20/C19 producers and attention consumer formulas;
// host-only, no HIP, no weights, no kernel/repair authoring.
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
#include <unordered_map>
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
constexpr uint32_t kPageCount = 8192;
constexpr uint32_t kPageBytes = 113920;
constexpr uint32_t kLatentBytes = 288;
constexpr uint32_t kKeyBytes = 68;
constexpr uint32_t kPageKeyOffset = 92160;
constexpr uint32_t kContextMax = 1048576;
constexpr uint32_t kSource20 = 3;
constexpr uint32_t kTmpBf16Bytes = 64u << 20;
constexpr int32_t kInvalidScale = -2;
constexpr uint32_t kErrInvalidArgument = 1;
constexpr uint32_t kErrNonfinite = 3;
constexpr uint32_t kMinDistGroups = 32768;
constexpr uint32_t kWorldSize = 3;

uint64_t mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

// ---- Source-mirror arithmetic: pinned hip/formats.hpp, cache.hip, runtime_ops.hip ----
uint32_t f2u(float x) { return std::bit_cast<uint32_t>(x); }
float u2f(uint32_t u) { return std::bit_cast<float>(u); }
float expand_bf16(uint16_t b) { return u2f(uint32_t(b) << 16); }

uint16_t bf16_src(float f) {
    uint32_t u = f2u(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0;
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
float e8m0_src(uint8_t s) {
    if (s == 255) return u2f(0x7fc00000u);
    return u2f(s ? uint32_t(s) << 23 : 0x00400000u);
}
float fp8_src(unsigned u) {
    unsigned m = u & 127u;
    unsigned mag = m < 8u ? f2u(float(m) * 0x1p-9f) : (m + 960u) << 20;
    if (m == 127u) mag = 0x7fc00000u;
    return u2f(mag | ((u & 128u) << 24));
}
float fp4_src(unsigned u) {
    unsigned m = u & 7u;
    unsigned mag = m < 2u ? m * 0x3f000000u : (252u + m) << 22;
    return u2f(mag | ((u & 8u) << 28));
}
bool valid_latent_scale(unsigned code) { return code > 0 && code < 127; }
uint8_t ceil_scale_src(float x) { return uint8_t((f2u(x) + 0x7fffffu) >> 23); }
uint8_t encode8_src(float x) {
    unsigned u = f2u(x), m = u & 0x7fffffffu;
    unsigned v = m < 0x3c800000u ? f2u(u2f(m) + 0x1p14f) - f2u(0x1p14f)
                                 : ((m + 0x7ffffu + ((m >> 20) & 1u)) >> 20) - 960u;
    return uint8_t(((u >> 24) & 128u) | (v > 126u ? 126u : v));
}
uint8_t encode4_src(float x) {
    float a = std::fabs(x);
    unsigned v = (a > .25f) + (a >= .75f) + (a > 1.25f) + (a >= 1.75f) +
                 (a > 2.5f) + (a >= 3.5f) + (a > 5.0f);
    return uint8_t(((f2u(x) >> 28) & 8u) | v);
}

bool unpack_window_src(const uint8_t *s, uint16_t *d) {
    bool ok = true;
    for (unsigned t = 0; t < 256; ++t) {
        float sc = e8m0_src(s[512u + t / 16u]);
        float x = fp8_src(s[2u * t]) * sc;
        float y = fp8_src(s[2u * t + 1u]) * sc;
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

// ---- Independent reference arithmetic (explicit formulas / LUT) ----
float ref_e4m3(unsigned u) {
    unsigned m = u & 127u;
    if (m == 127u) return u2f(0x7fc00000u);
    float v = 0.f;
    if (m == 0) v = 0.f;
    else if (m < 8) v = std::ldexp(float(m), -9);
    else {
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
    if (s == 255u) return u2f(0x7fc00000u);
    if (s == 0u) return std::ldexp(1.f, -127);
    return std::ldexp(1.f, int(s) - 127);
}
uint16_t ref_bf16(float f) {
    uint32_t u = f2u(f);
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
            for (unsigned n = 0; n < 16; ++n)
                lat[code][n] = lat_ok[code] ? ref_bf16(ref_e2m1(n) * ref_e4m3(code)) : 0x7fc0;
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
        d[2 * j] = t.lat[code][lat[j] & 15u];
        d[2 * j + 1] = t.lat[code][lat[j] >> 4];
        if (!t.lat_ok[code]) ok = false;
    }
    return ok;
}

// ---- Page pack mirror of pinned hip/cache.hip ----
void group_input(uint32_t g, uint16_t latent[512], uint16_t key[128]) {
    for (unsigned j = 0; j < 512; ++j) {
        uint64_t h = mix64((uint64_t(g) << 20) ^ (uint64_t(j) * 0x9e3779b97f4a7c15ull));
        if (j < 2) latent[j] = uint16_t(j == 1 ? 0x8000 : 0x0000);
        else {
            int v = int(h % 33) - 16;
            latent[j] = bf16_src(float(v) / 8.f);
        }
    }
    for (unsigned j = 0; j < 128; ++j) {
        uint64_t h = mix64((uint64_t(g) << 21) ^ (uint64_t(j) * 0xbf58476d1ce4e5b9ull));
        if (j < 2) key[j] = uint16_t(j == 1 ? 0x8000 : 0x0000);
        else key[j] = bf16_src(float(int(h % 17) - 8) / 4.f);
    }
}
void pack_latent_group(const uint16_t x[512], uint8_t dst[kLatentBytes], bool *bad) {
    bool err = false;
    for (unsigned g = 0; g < 32; ++g) {
        float peak = 0.f;
        for (unsigned j = 0; j < 16; ++j) {
            float v = expand_bf16(x[16 * g + j]);
            if (!std::isfinite(v)) err = true;
            peak = std::fmax(peak, std::fabs(v));
        }
        uint8_t code = encode8_src(std::fmax(peak, 6.f * 0x1p-9f) / 6.f);
        dst[256 + g] = code;
        float s = fp8_src(code);
        for (unsigned lane = 8 * g; lane < 8 * g + 8; ++lane) {
            float a = expand_bf16(x[2 * lane]), b = expand_bf16(x[2 * lane + 1]);
            if (!std::isfinite(a) || !std::isfinite(b)) err = true;
            dst[lane] = uint8_t(encode4_src(a / s) | (encode4_src(b / s) << 4));
        }
    }
    if (bad && err) *bad = true;
}
void pack_key_group(const uint16_t key[128], uint8_t dst[kKeyBytes], bool *bad) {
    bool err = false;
    for (unsigned g = 0; g < 4; ++g) {
        float peak = 0.f;
        for (unsigned j = 0; j < 32; ++j) {
            float v = expand_bf16(key[32 * g + j]);
            if (!std::isfinite(v)) err = true;
            peak = std::fmax(peak, std::fabs(v));
        }
        uint8_t code = ceil_scale_src(std::fmax(peak, 6.f * 0x1p-126f) / 6.f);
        dst[64 + g] = code;
        float s = e8m0_src(code);
        for (unsigned lane = 16 * g; lane < 16 * g + 16; ++lane) {
            float a = expand_bf16(key[2 * lane]), b = expand_bf16(key[2 * lane + 1]);
            if (!std::isfinite(a) || !std::isfinite(b)) err = true;
            dst[lane] = uint8_t(encode4_src(a / s) | (encode4_src(b / s) << 4));
        }
    }
    if (bad && err) *bad = true;
}

// ---- Deterministic synthetic packed window rows ----
std::array<uint8_t, kWindowBytes> packed_at(uint32_t pos) {
    std::array<uint8_t, kWindowBytes> p{};
    uint64_t h = mix64(uint64_t(pos) + 0x51ed2701ull);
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

// ---- Sparse synthetic page store; prefix pages synthesize, new pages materialize ----
struct PageData {
    std::array<uint8_t, kPageBytes> data{};
    std::array<uint8_t, 40> written{};
    bool row_written(uint32_t row) const { return (written[row >> 3] >> (row & 7u)) & 1u; }
    void mark_written(uint32_t row) { written[row >> 3] |= uint8_t(1u << (row & 7u)); }
};
struct PageStore {
    std::array<uint32_t, kPageStride> table{};
    std::vector<std::unique_ptr<PageData>> pages;
    uint64_t written_rows = 0, written_bytes = 0;
    PageStore() : pages(kPageCount) { table.fill(UINT32_MAX); }
    void set_history_pages(uint32_t used) {
        for (uint32_t lp = 0; lp < used && lp < kPageStride && lp < kPageCount; ++lp)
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
    void allocate_logical(uint32_t logical) {
        if (logical >= kPageStride || logical >= kPageCount) return;
        if (table[logical] >= kPageCount) table[logical] = logical;
    }
    void materialize(uint32_t page) {
        if (page < kPageCount && !pages[page]) pages[page] = std::make_unique<PageData>();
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
        generate_latent(page, row, out);
    }
    void write_packed_row(uint32_t page, uint32_t source, uint32_t in_page,
                          const uint8_t lat[kLatentBytes], const uint8_t key[kKeyBytes]) {
        materialize(page);
        uint32_t row = 64u * source + in_page;
        auto &p = *pages[page];
        std::memcpy(p.data.data() + size_t(row) * kLatentBytes, lat, kLatentBytes);
        std::memcpy(p.data.data() + kPageKeyOffset + size_t(row) * kKeyBytes, key, kKeyBytes);
        p.mark_written(row);
        written_rows++;
        written_bytes += kLatentBytes + kKeyBytes;
    }
};

// ---- LongKvBatch / split / index / dist formulas from pinned runtime_internal.hpp ----
uint32_t long_attention_rows(uint32_t pos, uint32_t remaining, uint32_t cr) {
    uint32_t rows = std::min(remaining, kAttnLongRowBatch);
    if (rows > 32 && (rows <= 48 || pos + 32 < std::max(uint32_t(kWindow), cr * kIndexTopK)))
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
uint32_t roll_kv_slots(const LongKvBatch &b, uint32_t cap) {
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
    if (q.cr != 2 || q.count < 2 || q.count > kAttnBatchRows || q.p0 > kContextMax - q.count)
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
bool dist_eligible(bool enabled, uint32_t world_size, uint32_t rank, uint32_t total_rows,
                   uint32_t n_groups, bool compact, bool in_graph, bool is_prefill) {
    uint32_t min_rows = is_prefill ? 4u : 3u;
    return enabled && world_size == kWorldSize && rank < kWorldSize && !compact && !in_graph &&
           n_groups >= kMinDistGroups && total_rows >= min_rows &&
           total_rows <= 8192u;
}

// ---- Top-k generator: deterministic, causal, bounded unique groups ----
void make_picks(uint32_t pos, uint32_t cr, std::vector<int32_t> &row) {
    row.assign(kIndexTopK, -1);
    uint32_t avail = cr ? (pos + 1) / cr : 0;
    uint32_t picks = std::min(avail, kIndexTopK);
    if (!picks) return;
    uint32_t rows_per_page = cr == 1 ? 128u : 64u;
    uint32_t t = 0;
    auto put = [&](int32_t g) { if (t < picks) row[t++] = g; };
    for (uint32_t j = 0; j < 32 && t < picks; ++j) {
        uint32_t g = avail > j ? avail - 1 - (j % 16u) : (j % avail);
        put(int32_t(g));
    }
    static constexpr uint32_t pages[] = {0, 1, 2, 3, 7, 15, 31, 63, 127, 255, 511, 1023,
                                         1535, 2047, 2559, 3071, 3135, 3136, 3137, 3167,
                                         3168, 3169, 3198, 3199, 3200, 3201};
    for (uint32_t pg : pages) {
        for (uint32_t off : {0u, rows_per_page - 1u}) {
            uint32_t g = pg * rows_per_page + off;
            if (g < avail && t < picks) put(int32_t(g));
        }
    }
    for (uint32_t j = 0; j < 256 && t < picks; ++j) {
        uint32_t span = std::min(avail, 512u);
        uint32_t g = uint32_t(mix64(uint64_t(pos) * 131u + j * 17u)) % span;
        put(int32_t(g));
    }
    for (uint32_t j = 0; j < 256 && t < picks; ++j) {
        uint32_t span = std::min(avail, 512u);
        uint32_t base = avail > span ? avail - span : 0;
        uint32_t g = base + uint32_t(mix64(uint64_t(pos) * 977u + j * 29u)) % span;
        put(int32_t(g));
    }
    while (t < picks) {
        if ((t % 29u) == 7u) { put(-1); continue; }
        uint32_t span = std::min(avail, 4096u);
        uint32_t base = avail > span ? avail - span : 0;
        uint32_t g = base + uint32_t(mix64(uint64_t(pos) * 37u + t)) % span;
        put(int32_t(g));
    }
}

// ---- Physical row buffers with provenance ----
struct RowMeta {
    uint64_t epoch = 0;
    uint32_t kind = 0; // 0 zero/uninit, 1 window position, 2 latent group
    uint32_t logical = 0;
    uint8_t valid = 0;
    uint8_t zero = 0;
};
struct RowBuf {
    std::string name;
    std::vector<uint16_t> words;
    std::vector<RowMeta> meta;
    void init(const char *n, size_t rows) {
        name = n;
        words.assign(rows * kHeadDim, 0xa5a5);
        meta.assign(rows, RowMeta{});
    }
    void ensure(size_t rows) {
        if (words.size() >= rows * kHeadDim) return;
        words.resize(rows * kHeadDim, 0xa5a5);
        meta.resize(rows);
    }
    void write(size_t slot, const uint16_t *src, uint32_t kind, uint32_t logical, uint64_t epoch) {
        std::memcpy(words.data() + slot * kHeadDim, src, kHeadDim * sizeof(uint16_t));
        meta[slot] = RowMeta{epoch, kind, logical, 1, 0};
    }
    void zero(size_t slot, uint64_t epoch) {
        std::memset(words.data() + slot * kHeadDim, 0, kHeadDim * sizeof(uint16_t));
        meta[slot] = RowMeta{epoch, 0, 0, 1, 1};
    }
    const uint16_t *row(size_t slot) const { return words.data() + slot * kHeadDim; }
    uint16_t *row_mut(size_t slot) { return words.data() + slot * kHeadDim; }
};

// Split hi bank aliases tmp_bf16: hi rows then overflow int32 map.
struct SplitHiBuf {
    std::vector<uint8_t> bytes;
    std::vector<RowMeta> meta;
    uint32_t overflow = 0;
    void init(uint32_t o) {
        overflow = o;
        size_t total = size_t(o) * kHeadDim * 2u + size_t(o) * sizeof(int32_t);
        if (total > kTmpBf16Bytes) total = 0;
        bytes.assign(total, 0xa5);
        meta.assign(o, RowMeta{});
    }
    void ensure(uint32_t o) {
        if (overflow == o && !bytes.empty()) return;
        size_t total = size_t(o) * kHeadDim * 2u + size_t(o) * sizeof(int32_t);
        if (total > kTmpBf16Bytes) total = 0;
        std::vector<uint8_t> nb(total, 0xa5);
        size_t copy = std::min(bytes.size(), nb.size());
        if (copy) std::memcpy(nb.data(), bytes.data(), copy);
        bytes.swap(nb);
        meta.resize(o);
        overflow = o;
    }
    uint16_t *row_mut(size_t slot) {
        return reinterpret_cast<uint16_t *>(bytes.data() + slot * kHeadDim * 2u);
    }
    const uint16_t *row(size_t slot) const {
        return reinterpret_cast<const uint16_t *>(bytes.data() + slot * kHeadDim * 2u);
    }
    int32_t *idx_map() {
        return reinterpret_cast<int32_t *>(bytes.data() + size_t(overflow) * kHeadDim * 2u);
    }
    const int32_t *idx_map() const {
        return reinterpret_cast<const int32_t *>(bytes.data() + size_t(overflow) * kHeadDim * 2u);
    }
    void write_row(size_t slot, const uint16_t *src, uint32_t kind, uint32_t logical,
                   uint64_t epoch) {
        std::memcpy(row_mut(slot), src, kHeadDim * sizeof(uint16_t));
        meta[slot] = RowMeta{epoch, kind, logical, 1, 0};
    }
};

struct OracleCache {
    struct Entry {
        uint64_t key = UINT64_MAX;
        std::array<uint16_t, kHeadDim> words{};
        bool ok = false;
    };
    std::vector<Entry> e;
    OracleCache() : e(16384) {}
    const Entry &get(const PageStore &pg, uint32_t page, uint32_t row) {
        uint64_t key = (uint64_t(page) << 20) ^ row;
        size_t idx = size_t((key * 0x9e3779b97f4a7c15ull) >> 50) & (e.size() - 1);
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
    uint32_t cr = 0, source = 0, tokens = 0, rows_per_page = 64;
    std::vector<uint8_t> ring;
    PageStore pages;
    uint64_t epoch = 0;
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
        pages.set_history_pages(used);
    }
};

struct PreparedTile {
    uint32_t p0 = 0, cnt = 0, cr = 0, source = 0, w_start = 0, win_span = 0;
    std::vector<uint8_t> window_tmp;
    std::vector<uint16_t> window_words;
    std::vector<uint8_t> window_ok;
    bool prepare(LayerState &st, uint32_t first, uint32_t count, uint32_t ratio,
                 uint32_t src, bool write_pages) {
        if (first != st.tokens || first > kContextMax - count || !count) return false;
        p0 = first;
        cnt = count;
        cr = ratio;
        source = src;
        w_start = p0 >= kWindow - 1 ? p0 - (kWindow - 1u) : 0;
        win_span = p0 + cnt - w_start;
        window_tmp.resize(size_t(win_span) * kWindowBytes);
        for (uint32_t t = 0; t < win_span; ++t) {
            uint32_t pos = w_start + t;
            if (pos < p0) {
                std::memcpy(window_tmp.data() + size_t(t) * kWindowBytes,
                            st.ring.data() + size_t(pos % kWindow) * kWindowBytes, kWindowBytes);
            } else {
                auto p = packed_at(pos);
                std::memcpy(window_tmp.data() + size_t(t) * kWindowBytes, p.data(), kWindowBytes);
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
        window_words.resize(size_t(win_span) * kHeadDim);
        window_ok.resize(win_span);
        for (uint32_t t = 0; t < win_span; ++t)
            window_ok[t] = unpack_window_ref(window_tmp.data() + size_t(t) * kWindowBytes,
                                             window_words.data() + size_t(t) * kHeadDim)
                               ? 1
                               : 0;
        if (write_pages && cr > 0) {
            uint32_t gcount = cr == 2 ? (p0 + cnt) / 2u - p0 / 2u : cnt;
            uint32_t gstart = cr == 2 ? p0 / 2u : p0;
            uint32_t used = (p0 + cnt + kWindow - 1u) / kWindow;
            for (uint32_t lp = 0; lp < used && lp < kPageStride && lp < kPageCount; ++lp)
                st.pages.allocate_logical(lp);
            for (uint32_t j = 0; j < gcount; ++j) {
                uint32_t g = gstart + j;
                uint32_t logical = g / st.rows_per_page;
                st.pages.allocate_logical(logical);
                uint32_t page = st.pages.table[logical];
                if (page >= kPageCount) return false;
                uint16_t lat_in[kHeadDim], key_in[128];
                uint8_t lat[kLatentBytes], key[kKeyBytes];
                bool bad = false;
                group_input(g, lat_in, key_in);
                pack_latent_group(lat_in, lat, &bad);
                pack_key_group(key_in, key, &bad);
                if (bad) return false;
                st.pages.write_packed_row(page, source, g % st.rows_per_page, lat, key);
            }
        }
        st.tokens = p0 + cnt;
        st.epoch++;
        return true;
    }
};

// ---- Route selection mirror of forward.cpp ----
enum Arm : uint32_t { kOriginal = 0, kC19 = 1, kC20 = 2 };
const char *arm_name(Arm a) {
    switch (a) {
        case kOriginal: return "original";
        case kC19: return "C19";
        case kC20: return "C20";
    }
    return "?";
}
struct Route {
    bool shared = false, selected = false, split = false, roll = false, single = false;
    SplitKv layout{};
};
Route route_for(uint32_t p0, uint32_t cnt, uint32_t cr, bool prefill, bool distributed,
                bool stable, Arm arm) {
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
    r.shared = cnt <= kAttnBatchRows && total_width <= kSoloKvWidth &&
               (total_width <= 2 * kAttnBatchRows ||
                (stable && n_run <= cnt * kIndexTopK));
    r.selected = !r.shared && stable && cnt * (kWindow + kIndexTopK) <= kSoloKvWidth;
    if (arm != kOriginal) {
        SplitReq sr{p0, cnt, cr, prefill, r.selected, distributed, true};
        SplitPlan sp = split_kv_plan(sr);
        if (sp.use) {
            r.split = true;
            r.layout = sp.layout;
        }
    }
    if (!r.shared && !r.selected && !r.split && arm == kC20) r.roll = true;
    return r;
}

struct ExpectCol {
    bool visible = false;
    int32_t slot = -1;
    uint32_t kind = 0;
    uint32_t logical = 0;
    const uint16_t *words = nullptr;
    bool ok = true;
    uint32_t group = UINT32_MAX;
};

ExpectCol expected_col(const PreparedTile &pt, const LayerState &st, const LongKvBatch &b,
                       uint32_t bi, const LongKvBatch::Row &row, uint32_t col,
                       const std::vector<int32_t> &picks_row, bool roll, uint32_t cap,
                       bool split, const SplitKv &lay, OracleCache &oc) {
    ExpectCol e{};
    if (!split) {
        if (col < row.windows) {
            uint32_t abs = b.window_start + row.window + col;
            e.visible = true;
            e.kind = 1;
            e.logical = abs;
            e.slot = roll ? int32_t(abs % cap) : int32_t(row.window + col);
            uint32_t woff = abs - pt.w_start;
            e.words = pt.window_words.data() + size_t(woff) * kHeadDim;
            e.ok = pt.window_ok[woff] != 0;
            return e;
        }
        uint32_t t = col - row.windows;
        if (t < b.max_picks) {
            if (t >= row.picks) return e;
            int32_t group = picks_row[t];
            if (group < 0) return e;
            uint32_t page = 0, prow = 0;
            if (!st.pages.resolve(uint32_t(group), pt.source, &page, &prow)) return e;
            const auto &oe = oc.get(st.pages, page, prow);
            e.visible = true;
            e.kind = 2;
            e.logical = uint32_t(group);
            e.group = uint32_t(group);
            e.slot = int32_t((roll ? cap : b.span) + bi * b.max_picks + t);
            e.words = oe.words.data();
            e.ok = oe.ok;
        }
        return e;
    }
    uint32_t pos = b.pos + bi;
    uint32_t lo = pos >= kWindow - 1u ? pos - (kWindow - 1u) : 0;
    uint32_t count = pos + 1 - lo;
    if (col < count) {
        uint32_t abs = lo + col;
        e.visible = true;
        e.kind = 1;
        e.logical = abs;
        e.slot = int32_t(abs - pt.w_start);
        uint32_t woff = abs - pt.w_start;
        e.words = pt.window_words.data() + size_t(woff) * kHeadDim;
        e.ok = pt.window_ok[woff] != 0;
        return e;
    }
    uint32_t t = col - count;
    uint32_t available = pt.cr ? (pos + 1) / pt.cr : 0;
    if (t >= kIndexTopK || t >= available) return e;
    int32_t group = picks_row[t];
    if (group < 0 || uint32_t(group) >= available) return e;
    uint32_t page = 0, prow = 0;
    if (!st.pages.resolve(uint32_t(group), pt.source, &page, &prow)) return e;
    uint8_t lat[kLatentBytes];
    st.pages.latent_bytes(page, prow, lat);
    bool malformed = false;
    for (unsigned s = 0; s < 32; ++s)
        if (!valid_latent_scale(lat[256 + s])) malformed = true;
    if (malformed) return e;
    const auto &oe = oc.get(st.pages, page, prow);
    e.visible = true;
    e.kind = 2;
    e.logical = uint32_t(group);
    e.group = uint32_t(group);
    if (uint32_t(group) < lay.dense)
        e.slot = int32_t(lay.win_span + uint32_t(group));
    else
        e.slot = int32_t(lay.split + (uint32_t(group) - lay.dense));
    e.words = oe.words.data();
    e.ok = oe.ok;
    return e;
}

struct FirstStale {
    bool found = false;
    uint32_t row = 0, bi = 0, col = 0;
    int32_t raw_index = 0, expected_index = 0;
    uint32_t actual_slot = 0, expected_slot = 0;
    uint32_t actual_logical = 0, expected_logical = 0;
    uint32_t actual_kind = 0, expected_kind = 0;
    uint64_t actual_epoch = 0;
    std::string buf;
    uint64_t actual_byte_offset = 0, expected_byte_offset = 0;
    uint32_t word = 0;
    uint16_t actual_word = 0, expected_word = 0;
    std::string why;
};

struct ConsumeResult {
    bool has_stale = false;
    FirstStale first;
    bool has_range_error = false;
    uint32_t range_row = 0, range_col = 0;
    int32_t range_raw = 0;
    bool has_missing = false;
    uint32_t missing_row = 0, missing_col = 0;
    uint64_t visible_reads = 0, stale_reads = 0, stale_rows = 0, rows = 0, cols = 0;
    uint64_t extra_reads = 0, range_errors = 0, missing_visible = 0;
};

void reject_err(uint32_t &device_error, uint32_t code) {
    if (device_error == 0) device_error = code;
}

void consume_chunk(const PreparedTile &pt, const LayerState &st, const LongKvBatch &b,
                   const std::vector<int32_t> &picks_all, const RowBuf &kv,
                   const SplitHiBuf *hi, const SplitKv &lay, bool split, bool roll,
                   uint32_t cap, const int32_t *indices, uint32_t width, uint32_t n,
                   OracleCache &oc, uint32_t &device_error, ConsumeResult &cr,
                   bool stop_on_first_stale, bool first_stale_per_row) {
    for (uint32_t bi = 0; bi < b.rows; ++bi) {
        if (stop_on_first_stale && cr.has_stale) return;
        uint32_t pos = b.pos + bi;
        auto row = b.row(bi);
        std::vector<int32_t> picks_row;
        std::vector<int32_t> tmp;
        const std::vector<int32_t> *pr = nullptr;
        // Caller passes picks_all only when b.rows rows match; recompute for safety.
        (void)picks_all;
        make_picks(pos, pt.cr, tmp);
        pr = &tmp;
        (void)picks_row;
        const int32_t *ir = indices + size_t(bi) * width;
        cr.rows++;
        bool row_stale = false;
        for (uint32_t col = 0; col < width; ++col) {
            cr.cols++;
            int32_t raw = ir[col];
            ExpectCol exp = expected_col(pt, st, b, bi, row, col, *pr, roll, cap, split, lay, oc);
            if (raw < -1 || raw >= int32_t(n)) {
                cr.range_errors++;
                reject_err(device_error, kErrInvalidArgument);
                if (!cr.has_range_error) {
                    cr.has_range_error = true;
                    cr.range_row = pos;
                    cr.range_col = col;
                    cr.range_raw = raw;
                }
                if (stop_on_first_stale) return;
                continue;
            }
            if (raw == -1) {
                if (exp.visible) {
                    cr.missing_visible++;
                    if (!cr.has_missing) {
                        cr.has_missing = true;
                        cr.missing_row = pos;
                        cr.missing_col = col;
                    }
                }
                continue;
            }
            if (!exp.visible) {
                cr.extra_reads++;
                cr.stale_reads++;
                if (!cr.has_stale) {
                    cr.has_stale = true;
                    FirstStale &f = cr.first;
                    f.found = true;
                    f.row = pos;
                    f.bi = bi;
                    f.col = col;
                    f.raw_index = raw;
                    f.expected_index = -1;
                    f.actual_slot = uint32_t(raw);
                    f.expected_slot = 0;
                    f.why = "extra_read";
                    if (split && uint32_t(raw) >= lay.split) {
                        uint32_t hr = uint32_t(raw) - lay.split;
                        f.buf = "tmp_bf16.hi";
                        f.actual_byte_offset = uint64_t(hr) * kHeadDim * 2u;
                        if (hi && hr < hi->overflow) {
                            f.actual_logical = hi->meta[hr].logical;
                            f.actual_kind = hi->meta[hr].kind;
                            f.actual_epoch = hi->meta[hr].epoch;
                            f.actual_word = hi->row(hr)[0];
                        }
                    } else {
                        f.buf = kv.name;
                        f.actual_byte_offset = uint64_t(raw) * kHeadDim * 2u;
                        f.actual_logical = kv.meta[raw].logical;
                        f.actual_kind = kv.meta[raw].kind;
                        f.actual_epoch = kv.meta[raw].epoch;
                        f.actual_word = kv.row(raw)[0];
                    }
                }
                row_stale = true;
                if (stop_on_first_stale) return;
                if (first_stale_per_row) break;
                continue;
            }
            const uint16_t *aw = nullptr;
            RowMeta am{};
            std::string bufname;
            uint64_t aoff = 0;
            if (split && raw >= int32_t(lay.split)) {
                uint32_t hr = uint32_t(raw) - uint32_t(lay.split);
                if (!hi || hr >= hi->overflow) {
                    cr.range_errors++;
                    reject_err(device_error, kErrInvalidArgument);
                    continue;
                }
                aw = hi->row(hr);
                am = hi->meta[hr];
                bufname = "tmp_bf16.hi";
                aoff = uint64_t(hr) * kHeadDim * 2u;
            } else {
                aw = kv.row(uint32_t(raw));
                am = kv.meta[uint32_t(raw)];
                bufname = kv.name;
                aoff = uint64_t(raw) * kHeadDim * 2u;
            }
            cr.visible_reads++;
            uint32_t diff_word = kHeadDim;
            for (uint32_t w = 0; w < kHeadDim; ++w) {
                if (aw[w] != exp.words[w]) {
                    diff_word = w;
                    break;
                }
            }
            bool slot_bad = raw != exp.slot;
            bool meta_bad = !am.valid || am.kind != exp.kind || am.logical != exp.logical;
            bool content_bad = diff_word != kHeadDim;
            if (slot_bad || meta_bad || content_bad) {
                cr.stale_reads++;
                if (!cr.has_stale) {
                    cr.has_stale = true;
                    FirstStale &f = cr.first;
                    f.found = true;
                    f.row = pos;
                    f.bi = bi;
                    f.col = col;
                    f.raw_index = raw;
                    f.expected_index = exp.slot;
                    f.actual_slot = uint32_t(raw);
                    f.expected_slot = uint32_t(exp.slot);
                    f.actual_logical = am.logical;
                    f.expected_logical = exp.logical;
                    f.actual_kind = am.kind;
                    f.expected_kind = exp.kind;
                    f.actual_epoch = am.epoch;
                    f.buf = bufname;
                    f.actual_byte_offset = aoff;
                    if (split && exp.slot >= int32_t(lay.split)) {
                        uint32_t hr = uint32_t(exp.slot) - lay.split;
                        f.expected_byte_offset = uint64_t(hr) * kHeadDim * 2u;
                    } else {
                        f.expected_byte_offset = uint64_t(exp.slot) * kHeadDim * 2u;
                    }
                    f.word = diff_word;
                    if (diff_word < kHeadDim) {
                        f.actual_word = aw[diff_word];
                        f.expected_word = exp.words[diff_word];
                    } else {
                        f.actual_word = aw[0];
                        f.expected_word = exp.words[0];
                    }
                    if (slot_bad) f.why = "slot_mismatch";
                    else if (meta_bad) f.why = "provenance_mismatch";
                    else f.why = "content_mismatch";
                }
                row_stale = true;
                if (stop_on_first_stale) return;
                if (first_stale_per_row) break;
            }
        }
        if (row_stale) cr.stale_rows++;
    }
}

struct Inject {
    bool miss_all_chunks = false;
    int miss_chunk = -1;
    int split_fail_stage = 0; // 0 none, 1 build, 2 remap, 3 attend
    int split_fail_chunk = 0; // 0-based chunk index for remap/attend
    bool ignore_split_status = false;
    uint32_t cap = kRollKvRows;
    bool no_wrap_mutation = false;
    int corrupt_chunk = -1;
    uint32_t corrupt_word = 0;
    int corrupt_index_n_chunk = -1;
    bool idx_src = false;
    uint32_t rank = 0;
    uint32_t world_size = kWorldSize;
    bool dist_enabled = true;
    bool count_rows_mode = false;
    bool stop_on_first = true;
};

struct RunOutcome {
    bool prep_ok = false;
    bool status_ok = true;
    uint32_t device_error = 0;
    bool callback_emitted = false;
    std::string event;
    uint32_t affected_row = UINT32_MAX;
    ConsumeResult consume;
    uint64_t producer_calls = 0, missed_launches = 0, remap_calls = 0, consumer_calls = 0;
    uint64_t window_writes = 0, pick_writes = 0, map_writes = 0, kv_write_bytes = 0;
    uint64_t page_rows_written = 0, page_write_bytes = 0;
    uint64_t alias_collisions = 0;
    bool build_failed = false, remap_failed = false, attend_failed = false;
    uint32_t fail_stage = 0, fail_chunk = 0;
    Route route{};
};

struct Workspace {
    RowBuf kv;
    SplitHiBuf hi;
    std::vector<int32_t> idx_batch;
    std::vector<int32_t> map;
    std::vector<int32_t> hi_idx;
    Workspace() : idx_batch(size_t(kAttnBatchRows) * (kWindow + kIndexTopK), 0x5a5a5a5a) {}
};

void finish_visible_event(RunOutcome &out, uint32_t rank) {
    if (!out.status_ok) {
        out.event = "callback_suppressed_by_status";
        out.callback_emitted = false;
        return;
    }
    if (out.device_error != 0) {
        out.event = "callback_suppressed_by_status";
        out.callback_emitted = false;
        return;
    }
    if (rank != 0) {
        out.event = "callback_suppressed_by_rank";
        out.callback_emitted = false;
        return;
    }
    if (out.consume.has_stale || out.consume.has_missing) {
        out.event = "callback_wrong_continuation";
        out.callback_emitted = true;
        if (out.consume.has_stale) out.affected_row = out.consume.first.row;
        else out.affected_row = out.consume.missing_row;
        return;
    }
    out.event = "callback_ok";
    out.callback_emitted = true;
}

RunOutcome run_tile(LayerState &st, uint32_t p0, uint32_t cnt, uint32_t cr, uint32_t source,
                    bool prefill, bool stable, Arm arm, const Inject &inj, Workspace &ws,
                    bool reset_workspace) {
    RunOutcome out;
    PreparedTile pt;
    uint64_t pages_before_rows = st.pages.written_rows;
    uint64_t pages_before_bytes = st.pages.written_bytes;
    if (!pt.prepare(st, p0, cnt, cr, source, true)) {
        out.prep_ok = false;
        return out;
    }
    out.prep_ok = true;
    out.page_rows_written = st.pages.written_rows - pages_before_rows;
    out.page_write_bytes = st.pages.written_bytes - pages_before_bytes;
    uint32_t n_groups = cr ? (p0 + cnt) / cr : 0;
    bool distributed = inj.idx_src && cr != 0 &&
                       dist_eligible(inj.dist_enabled, inj.world_size, inj.rank, cnt, n_groups,
                                     false, false, prefill);
    Route route = route_for(p0, cnt, cr, prefill, distributed, stable, arm);
    out.route = route;
    if (reset_workspace) {
        ws.idx_batch.assign(size_t(kAttnBatchRows) * (kWindow + kIndexTopK), 0x5a5a5a5a);
        ws.map.assign(kSoloKvWidth, 0x5a5a5a5a);
    }
    OracleCache oc;
    uint64_t epoch = st.epoch;
    if (route.split) {
        const SplitKv &lay = route.layout;
        if (reset_workspace) {
            ws.kv.init("bank", lay.split);
            ws.map.assign(lay.split, 0x5a5a5a5a);
            ws.hi.init(lay.overflow);
        } else {
            ws.kv.ensure(lay.split);
            if (ws.map.size() < lay.split) ws.map.resize(lay.split, 0x5a5a5a5a);
            ws.hi.ensure(lay.overflow);
        }
        out.remap_calls = 0;
        // Build launch (status checked before any remap/consumer).
        out.producer_calls++;
        bool fail_build = inj.split_fail_stage == 1 && inj.split_fail_chunk == 0;
        if (fail_build) {
            out.build_failed = true;
            out.fail_stage = 1;
            out.fail_chunk = 0;
            if (!inj.ignore_split_status) {
                out.status_ok = false;
                out.event = "callback_suppressed_by_status";
                finish_visible_event(out, inj.rank);
                return out;
            }
        } else {
            bool err = false;
            for (uint32_t r = 0; r < lay.win_span; ++r) {
                uint16_t row[kHeadDim];
                bool ok = unpack_window_src(pt.window_tmp.data() + size_t(r) * kWindowBytes, row);
                if (!ok) { err = true; reject_err(out.device_error, kErrNonfinite); }
                ws.kv.write(r, row, 1, p0 >= kWindow - 1 ? p0 - (kWindow - 1) + r : r, epoch);
                ws.map[r] = int32_t(r);
                out.window_writes++;
                out.kv_write_bytes += kHeadDim * 2u;
            }
            for (uint32_t j = 0; j < lay.dense; ++j) {
                uint32_t slot = lay.win_span + j;
                uint16_t row[kHeadDim];
                int32_t out_idx = int32_t(slot);
                uint32_t page = 0, prow = 0;
                if (!st.pages.resolve(j, source, &page, &prow)) {
                    zero_kv_row(row);
                    out_idx = -1;
                } else {
                    uint8_t lat[kLatentBytes];
                    st.pages.latent_bytes(page, prow, lat);
                    bool malformed = false;
                    for (unsigned s = 0; s < 32; ++s)
                        if (!valid_latent_scale(lat[256 + s])) malformed = true;
                    if (malformed) {
                        zero_kv_row(row);
                        out_idx = kInvalidScale;
                    } else {
                        bool ok = unpack_latent_src(lat, row);
                        if (!ok) err = true;
                        out_idx = int32_t(slot);
                    }
                }
                if (out_idx == -1) ws.kv.zero(slot, epoch);
                else ws.kv.write(slot, row, 2, j, epoch);
                ws.map[slot] = out_idx;
                out.pick_writes++;
                out.kv_write_bytes += kHeadDim * 2u;
                out.map_writes++;
            }
            for (uint32_t o = 0; o < lay.overflow; ++o) {
                uint32_t group = lay.dense + o;
                uint16_t row[kHeadDim];
                int32_t out_idx = int32_t(lay.split + o);
                uint32_t page = 0, prow = 0;
                if (!st.pages.resolve(group, source, &page, &prow)) {
                    zero_kv_row(row);
                    out_idx = -1;
                } else {
                    uint8_t lat[kLatentBytes];
                    st.pages.latent_bytes(page, prow, lat);
                    bool malformed = false;
                    for (unsigned s = 0; s < 32; ++s)
                        if (!valid_latent_scale(lat[256 + s])) malformed = true;
                    if (malformed) {
                        zero_kv_row(row);
                        out_idx = kInvalidScale;
                    } else {
                        bool ok = unpack_latent_src(lat, row);
                        if (!ok) err = true;
                        out_idx = int32_t(lay.split + o);
                    }
                }
                if (out_idx == -1) {
                    std::memset(ws.hi.row_mut(o), 0, kHeadDim * sizeof(uint16_t));
                    ws.hi.meta[o] = RowMeta{epoch, 0, 0, 1, 1};
                } else {
                    ws.hi.write_row(o, row, 2, group, epoch);
                }
                ws.hi.idx_map()[o] = out_idx;
                out.pick_writes++;
                out.kv_write_bytes += kHeadDim * 2u;
                out.map_writes++;
            }
            (void)err;
        }
        // Phase 1: stage all remap chunks before any consumer launch.
        uint32_t staged = 0;
        uint32_t chunk_index = 0;
        for (uint32_t off = 0; off < cnt;) {
            LongKvBatch b(p0 + off, cnt - off, cr);
            if (inj.split_fail_stage == 2 && int(chunk_index) == inj.split_fail_chunk) {
                out.remap_failed = true;
                out.fail_stage = 2;
                out.fail_chunk = chunk_index;
                if (!inj.ignore_split_status) {
                    out.status_ok = false;
                    out.event = "callback_suppressed_by_status";
                    finish_visible_event(out, inj.rank);
                    return out;
                }
            } else {
                out.remap_calls++;
                for (uint32_t bi = 0; bi < b.rows; ++bi) {
                    uint32_t pos = b.pos + bi;
                    std::vector<int32_t> picks;
                    make_picks(pos, cr, picks);
                    int32_t *dst = ws.idx_batch.data() + staged + size_t(bi) * b.stride;
                    for (uint32_t col = 0; col < b.stride; ++col) {
                        int32_t idx = split_kv_index(
                            pos, col, pt.w_start, lay.win_span, cr, lay.dense,
                            reinterpret_cast<const uint32_t *>(picks.data()), ws.map.data(),
                            ws.hi.idx_map());
                        if (idx == kInvalidScale) {
                            reject_err(out.device_error, kErrNonfinite);
                            idx = -1;
                        } else if (idx < 0) {
                            idx = -1;
                        }
                        dst[col] = idx;
                        out.map_writes++;
                    }
                }
                staged += b.rows * b.stride;
            }
            off += b.rows;
            ++chunk_index;
        }
        // Phase 2: consumer launches.
        staged = 0;
        chunk_index = 0;
        bool count_rows = inj.count_rows_mode;
        bool stop_first = inj.stop_on_first && !count_rows;
        for (uint32_t off = 0; off < cnt;) {
            LongKvBatch b(p0 + off, cnt - off, cr);
            if (inj.split_fail_stage == 3 && int(chunk_index) == inj.split_fail_chunk) {
                out.attend_failed = true;
                out.fail_stage = 3;
                out.fail_chunk = chunk_index;
                out.status_ok = false;
                finish_visible_event(out, inj.rank);
                return out;
            }
            out.consumer_calls++;
            consume_chunk(pt, st, b, {}, ws.kv, &ws.hi, lay, true, false, kRollKvRows,
                          ws.idx_batch.data() + staged, b.stride, lay.slots, oc,
                          out.device_error, out.consume, stop_first, count_rows);
            off += b.rows;
            staged += b.rows * b.stride;
            ++chunk_index;
            if (stop_first && (out.consume.has_stale || out.consume.has_range_error)) break;
        }
        finish_visible_event(out, inj.rank);
        return out;
    }
    // Non-split batch/rolling route.
    uint32_t max_slots = 0;
    for (uint32_t off = 0; off < cnt;) {
        LongKvBatch b(p0 + off, cnt - off, cr);
        max_slots = std::max(max_slots, route.roll ? roll_kv_slots(b, inj.cap) : b.slots());
        off += b.rows;
    }
    if (reset_workspace) ws.kv.init("tmp_bf16", max_slots);
    else ws.kv.ensure(max_slots);
    uint32_t chunk_index = 0;
    uint32_t staged = 0;
    (void)staged;
    bool count_rows = inj.count_rows_mode;
    bool stop_first = inj.stop_on_first && !count_rows;
    for (uint32_t off = 0; off < cnt;) {
        LongKvBatch b(p0 + off, cnt - off, cr);
        std::vector<int32_t> picks_all(size_t(b.rows) * kIndexTopK, -1);
        for (uint32_t bi = 0; bi < b.rows; ++bi) {
            std::vector<int32_t> row;
            make_picks(b.pos + bi, cr, row);
            std::memcpy(picks_all.data() + size_t(bi) * kIndexTopK, row.data(),
                        kIndexTopK * sizeof(int32_t));
        }
        out.producer_calls++;
        bool miss = inj.miss_all_chunks || int(chunk_index) == inj.miss_chunk;
        if (miss) {
            out.missed_launches++;
        } else {
            const bool roll = route.roll;
            const uint32_t cap = inj.cap;
            const bool roll_first = off == 0;
            uint32_t wblocks = (roll && !roll_first) ? 1u : (b.span + b.rows - 1) / b.rows;
            std::vector<int32_t> alias_seen(roll ? cap : 0u, -1);
            for (uint32_t bi = 0; bi < b.rows; ++bi) {
                auto row = b.row(bi);
                int32_t *indices = ws.idx_batch.data() + size_t(bi) * b.stride;
                for (uint32_t block = 0; block < wblocks; ++block) {
                    uint32_t slot = block * b.rows + bi;
                    uint32_t count = (roll && !roll_first) ? b.rows : b.span;
                    if (slot >= count) continue;
                    uint32_t woff = roll ? b.span - count + slot : slot;
                    uint32_t dst = roll ? (b.window_start + woff) % cap : woff;
                    if (roll) {
                        if (alias_seen[dst] != -1 && alias_seen[dst] != int32_t(woff)) {
                            out.alias_collisions++;
                        }
                        alias_seen[dst] = int32_t(woff);
                    }
                    uint16_t words[kHeadDim];
                    bool ok = unpack_window_src(
                        pt.window_tmp.data() + size_t(b.window_start - pt.w_start + woff) * kWindowBytes,
                        words);
                    if (!ok) reject_err(out.device_error, kErrNonfinite);
                    uint32_t abs = b.window_start + woff;
                    ws.kv.write(dst, words, 1, abs, epoch);
                    out.window_writes++;
                    out.kv_write_bytes += kHeadDim * 2u;
                    if (block == 0) {
                        for (uint32_t col = 0; col < 256; ++col) {
                            if (col < row.windows) {
                                int32_t base = roll ? int32_t((b.window_start + row.window) % cap)
                                                    : int32_t(row.window);
                                int32_t v = base + int32_t(col);
                                if (roll && !inj.no_wrap_mutation && v >= int32_t(cap))
                                    v -= int32_t(cap);
                                indices[col] = v;
                                out.map_writes++;
                            } else if (col + b.max_picks < b.stride) {
                                indices[col + b.max_picks] = -1;
                                out.map_writes++;
                            }
                        }
                    }
                }
                for (uint32_t t = 0; t < b.max_picks; ++t) {
                    uint32_t slot = uint32_t(roll ? cap : b.span) + bi * b.max_picks + t;
                    int32_t *out_idx = indices + row.windows + t;
                    out.pick_writes++;
                    out.kv_write_bytes += kHeadDim * 2u;
                    out.map_writes++;
                    if (t >= row.picks) {
                        ws.kv.zero(slot, epoch);
                        *out_idx = -1;
                        continue;
                    }
                    int32_t group = picks_all[size_t(bi) * kIndexTopK + t];
                    if (group < 0) {
                        ws.kv.zero(slot, epoch);
                        *out_idx = -1;
                        continue;
                    }
                    uint32_t page = 0, prow = 0;
                    if (!st.pages.resolve(uint32_t(group), source, &page, &prow)) {
                        ws.kv.zero(slot, epoch);
                        *out_idx = -1;
                        continue;
                    }
                    uint8_t lat[kLatentBytes];
                    st.pages.latent_bytes(page, prow, lat);
                    uint16_t words[kHeadDim];
                    bool ok = unpack_latent_src(lat, words);
                    if (!ok) reject_err(out.device_error, kErrNonfinite);
                    ws.kv.write(slot, words, 2, uint32_t(group), epoch);
                    *out_idx = int32_t(slot);
                }
            }
        }
        // Optional corruption with equal byte counts after producer, before consumer.
        if (inj.corrupt_chunk >= 0 && int(chunk_index) == inj.corrupt_chunk && !miss) {
            auto row0 = b.row(0);
            std::vector<int32_t> picks0;
            make_picks(b.pos, cr, picks0);
            ExpectCol e = expected_col(pt, st, b, 0, row0, 0, picks0, route.roll, inj.cap,
                                       false, SplitKv{}, oc);
            if (e.visible && e.slot >= 0 && uint32_t(e.slot) < ws.kv.meta.size()) {
                ws.kv.row_mut(uint32_t(e.slot))[inj.corrupt_word] ^= 0x0001u;
            }
        }
        if (inj.corrupt_index_n_chunk >= 0 && int(chunk_index) == inj.corrupt_index_n_chunk) {
            uint32_t n = route.roll ? roll_kv_slots(b, inj.cap) : b.slots();
            ws.idx_batch[0] = int32_t(n);
        }
        out.consumer_calls++;
        consume_chunk(pt, st, b, picks_all, ws.kv, nullptr, SplitKv{}, false, route.roll,
                      inj.cap, ws.idx_batch.data(), b.stride,
                      route.roll ? roll_kv_slots(b, inj.cap) : b.slots(), oc,
                      out.device_error, out.consume, stop_first, count_rows);
        off += b.rows;
        ++chunk_index;
        if (stop_first && (out.consume.has_stale || out.consume.has_range_error)) break;
    }
    finish_visible_event(out, inj.rank);
    return out;
}

// ---- Test harness ----
uint64_t g_checks = 0, g_fails = 0;
bool check(bool cond, const char *what) {
    g_checks++;
    if (!cond) {
        g_fails++;
        std::printf("FAIL %s\n", what);
    }
    return cond;
}

void print_outcome(const char *name, Arm arm, const RunOutcome &o) {
    const auto &c = o.consume;
    std::printf("case %-34s arm=%-8s route=%-8s status=%s stale=%d rows=%llu reads=%llu "
                "missed=%llu range=%d event=%s",
                name, arm_name(arm),
                o.route.single ? "single" : o.route.split ? "split" :
                o.route.selected ? "selected" : o.route.roll ? "roll" : "batch",
                o.status_ok ? "OK" : "ERR", c.has_stale ? 1 : 0,
                (unsigned long long)c.stale_rows, (unsigned long long)c.visible_reads,
                (unsigned long long)o.missed_launches, c.has_range_error ? 1 : 0,
                o.event.c_str());
    if (o.affected_row != UINT32_MAX) std::printf(" affected_row=%u", o.affected_row);
    if (c.has_stale) {
        const auto &f = c.first;
        std::printf(" first=(row=%u col=%u raw=%d exp=%d slot=%u exp_slot=%u why=%s buf=%s "
                    "phys=%llu exp_phys=%llu actual_logical=%u expected_logical=%u "
                    "actual_kind=%u expected_kind=%u word=%u aw=0x%04x ew=0x%04x)",
                    f.row, f.col, f.raw_index, f.expected_index, f.actual_slot, f.expected_slot,
                    f.why.c_str(), f.buf.c_str(), (unsigned long long)f.actual_byte_offset,
                    (unsigned long long)f.expected_byte_offset, f.actual_logical,
                    f.expected_logical, f.actual_kind, f.expected_kind, f.word,
                    f.actual_word, f.expected_word);
    }
    if (c.has_range_error)
        std::printf(" range=(row=%u col=%u raw=%d)", c.range_row, c.range_col, c.range_raw);
    std::printf(" dev_err=%u writes=%llu/%llu map=%llu page_rows=%llu alias=%llu\n",
                o.device_error, (unsigned long long)o.window_writes,
                (unsigned long long)o.pick_writes, (unsigned long long)o.map_writes,
                (unsigned long long)o.page_rows_written, (unsigned long long)o.alias_collisions);
}

bool test_codec() {
    bool ok_win = true, ok_lat = true;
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
        }
    }
    uint8_t z[kWindowBytes]{};
    for (unsigned g = 0; g < 16; ++g) z[512 + g] = 127;
    for (unsigned k = 0; k < 32; ++k) { z[2 * k] = 0x00; z[2 * k + 1] = 0x80; }
    uint16_t dz[kHeadDim];
    if (!unpack_window_src(z, dz)) ok_win = false;
    for (unsigned k = 0; k < 32; ++k)
        if (dz[2 * k] != 0x0000 || dz[2 * k + 1] != 0x8000) ok_win = false;
    for (unsigned code = 0; code < 256; ++code) {
        for (unsigned byte = 0; byte < 256; ++byte) {
            uint8_t lat[kLatentBytes];
            std::fill_n(lat, 256, uint8_t(byte));
            std::fill_n(lat + 256, 32, uint8_t(code));
            uint16_t a[kHeadDim], b[kHeadDim];
            bool oa = unpack_latent_src(lat, a);
            bool ob = unpack_latent_ref(lat, b);
            if (oa != ob || std::memcmp(a, b, sizeof(a)) != 0) ok_lat = false;
        }
    }
    bool ok_wrap = true;
    for (uint32_t base = 0; base < kRollKvRows; ++base) {
        for (uint32_t col = 0; col < kWindow; ++col) {
            int32_t v = int32_t(base) + int32_t(col);
            if (v >= int32_t(kRollKvRows)) v -= int32_t(kRollKvRows);
            if (v != int32_t((base + col) % kRollKvRows)) ok_wrap = false;
        }
    }
    bool ok = ok_win && ok_lat && ok_wrap;
    std::printf("codec win_pairs=65536 lat_rows=65536 signed_zero=ok wrap191=ok ok=%d %s\n",
                ok ? 1 : 0, ok ? "PASS" : "FAIL");
    return check(ok, "codec/arithmetic cross-check");
}

struct ScenarioStats {
    RunOutcome last;
};

void run_clean_controls() {
    // Rolling route cr=1, 512 rows (8 chunks of 64), prefix history at 405504.
    for (Arm arm : {kOriginal, kC19, kC20}) {
        LayerState st(1, kSource20, 405504);
        Workspace ws;
        Inject inj;
        RunOutcome o = run_tile(st, 405504, 512, 1, kSource20, true, true, arm, inj, ws, true);
        print_outcome("clean_roll_r1_405504", arm, o);
        check(o.prep_ok && o.status_ok && o.device_error == 0, "clean roll status");
        check(!o.consume.has_stale && !o.consume.has_range_error && !o.consume.has_missing,
              "clean roll no stale");
        check(o.event == "callback_ok" && o.callback_emitted, "clean roll callback_ok");
        if (arm == kC20) check(o.alias_collisions == 0, "clean C20 rolling no alias");
    }
    // Split route cr=2, 640 rows at p0=327416 (prefill, not distributed): two
    // consecutive same-sized tiles on one state/workspace.
    for (Arm arm : {kOriginal, kC19, kC20}) {
        LayerState st(2, 2, 326776);
        Workspace ws;
        Inject inj;
        RunOutcome o1 = run_tile(st, 326776, 640, 2, 2, true, true, arm, inj, ws, true);
        RunOutcome o2 = run_tile(st, 327416, 640, 2, 2, true, true, arm, inj, ws, false);
        print_outcome("clean_split_two_tiles", arm, o2);
        check(o1.prep_ok && o1.status_ok && !o1.consume.has_stale && o1.event == "callback_ok",
              "clean split tile1");
        check(o2.prep_ok && o2.status_ok && o2.device_error == 0, "clean split tile2 status");
        check(!o2.consume.has_stale && !o2.consume.has_range_error && !o2.consume.has_missing,
              "clean split tile2 no stale");
        check(o2.event == "callback_ok" && o2.callback_emitted, "clean split tile2 callback_ok");
    }
    // Nonmatching tail clean control (544 rows: eight 64-row chunks + 32-row tail).
    for (Arm arm : {kOriginal, kC19, kC20}) {
        LayerState st(1, kSource20, 405504);
        Workspace ws;
        Inject inj;
        RunOutcome o = run_tile(st, 405504, 544, 1, kSource20, true, true, arm, inj, ws, true);
        print_outcome("clean_nonmatching_tail", arm, o);
        check(o.prep_ok && o.status_ok && !o.consume.has_stale && !o.consume.has_range_error,
              "clean tail no stale");
        check(o.event == "callback_ok", "clean tail callback_ok");
    }
}

void run_missed_second_chunk() {
    for (Arm arm : {kOriginal, kC19, kC20}) {
        LayerState st(1, kSource20, 405504);
        Workspace ws;
        Inject inj;
        inj.miss_chunk = 1;
        RunOutcome o = run_tile(st, 405504, 512, 1, kSource20, true, true, arm, inj, ws, true);
        print_outcome("miss_second_chunk_r1_512", arm, o);
        check(o.prep_ok && o.status_ok && o.missed_launches == 1, "miss second launch count");
        check(o.consume.has_stale && o.consume.first.row == 405504 + 64 &&
                  o.consume.first.col == 0,
              "miss second first stale row/col");
        check(o.device_error == 0 && o.event == "callback_wrong_continuation" &&
                  o.callback_emitted && o.affected_row == 405504 + 64,
              "miss second wrong continuation");
    }
    // cr=2 distributed rolling route (split disabled), two 64-row chunks.
    for (Arm arm : {kOriginal, kC19, kC20}) {
        LayerState st(2, 0, 405504);
        Workspace ws;
        Inject inj;
        inj.idx_src = true;
        inj.miss_chunk = 1;
        RunOutcome o = run_tile(st, 405504, 512, 2, 0, true, true, arm, inj, ws, true);
        print_outcome("miss_second_chunk_r2_dist", arm, o);
        check(o.prep_ok && o.status_ok && o.missed_launches == 1, "miss second r2 count");
        check(o.consume.has_stale && o.consume.first.row == 405504 + 64 &&
                  o.consume.first.col == 0,
              "miss second r2 first stale");
        check(o.event == "callback_wrong_continuation", "miss second r2 wrong continuation");
    }
}

void run_nonmatching_tail_missed() {
    for (Arm arm : {kOriginal, kC19, kC20}) {
        LayerState st(1, kSource20, 405504);
        Workspace ws;
        Inject inj;
        inj.miss_chunk = 8; // tail 32-row chunk after eight 64-row chunks
        RunOutcome o = run_tile(st, 405504, 544, 1, kSource20, true, true, arm, inj, ws, true);
        print_outcome("miss_nonmatching_tail", arm, o);
        check(o.prep_ok && o.status_ok && o.missed_launches == 1, "tail miss count");
        check(o.consume.has_stale && o.consume.first.row == 405504 + 512 &&
                  o.consume.first.col == 0,
              "tail first stale row/col");
        check(o.event == "callback_wrong_continuation", "tail wrong continuation");
    }
}

void run_two_4096_tiles() {
    for (Arm arm : {kOriginal, kC19, kC20}) {
        LayerState st(1, kSource20, 401408);
        Workspace ws;
        Inject clean;
        RunOutcome o1 = run_tile(st, 401408, 4096, 1, kSource20, true, true, arm, clean, ws, true);
        print_outcome("tile1_4096_clean", arm, o1);
        check(o1.prep_ok && o1.status_ok && !o1.consume.has_stale &&
                  !o1.consume.has_range_error && o1.event == "callback_ok",
              "tile1 4096 clean");
        Inject miss;
        miss.miss_all_chunks = true;
        miss.count_rows_mode = true;
        RunOutcome o2 = run_tile(st, 405504, 4096, 1, kSource20, true, true, arm, miss, ws, false);
        print_outcome("tile2_4096_missed_all", arm, o2);
        check(o2.prep_ok && o2.status_ok && o2.missed_launches == 64, "tile2 64 missed launches");
        check(o2.consume.has_stale && o2.consume.first.row == 405504 &&
                  o2.consume.first.col == 0,
              "tile2 first stale row0 col0");
        check(o2.consume.stale_rows == 4096, "tile2 stale rows == 4096");
        check(o2.event == "callback_wrong_continuation" && o2.affected_row == 405504,
              "tile2 wrong continuation");
    }
}

void run_split_delayed_failure() {
    // Two consecutive same-sized split tiles: tile1 valid, tile2 injected failure.
    // Delayed remap failure at chunk 5 (0-based 5) after earlier staged remaps.
    for (Arm arm : {kC19, kC20}) {
        LayerState st(2, 2, 326776);
        Workspace ws;
        Inject clean;
        RunOutcome o1 = run_tile(st, 326776, 640, 2, 2, true, true, arm, clean, ws, true);
        check(o1.prep_ok && o1.status_ok && !o1.consume.has_stale, "delayed split tile1 clean");
        Inject fail;
        fail.split_fail_stage = 2;
        fail.split_fail_chunk = 5;
        RunOutcome o2 = run_tile(st, 327416, 640, 2, 2, true, true, arm, fail, ws, false);
        print_outcome("split_delayed_remap_fail", arm, o2);
        check(o2.prep_ok && !o2.status_ok && o2.remap_failed && o2.remap_calls == 5 &&
                  o2.fail_stage == 2 && o2.fail_chunk == 5,
              "delayed remap failure status/chunk");
        check(o2.consumer_calls == 0 && !o2.consume.has_stale &&
                  o2.consume.visible_reads == 0,
              "delayed failure no consumer/stale read");
        check(o2.event == "callback_suppressed_by_status" && !o2.callback_emitted,
              "delayed failure suppressed callback");
    }
    // Build failure at launch, honored: same no-consumer contract.
    for (Arm arm : {kC19, kC20}) {
        LayerState st(2, 2, 326776);
        Workspace ws;
        Inject clean;
        RunOutcome o1 = run_tile(st, 326776, 640, 2, 2, true, true, arm, clean, ws, true);
        check(o1.status_ok, "split build fail tile1 clean");
        Inject fail;
        fail.split_fail_stage = 1;
        fail.split_fail_chunk = 0;
        RunOutcome o2 = run_tile(st, 327416, 640, 2, 2, true, true, arm, fail, ws, false);
        print_outcome("split_build_fail_honored", arm, o2);
        check(o2.build_failed && !o2.status_ok && o2.consumer_calls == 0 &&
                  !o2.consume.has_stale && o2.event == "callback_suppressed_by_status",
              "build failure honored");
    }
    // Checked mutation: ignore split build status, run consumer on stale tile1 state.
    for (Arm arm : {kC19, kC20}) {
        LayerState st(2, 2, 326776);
        Workspace ws;
        Inject clean;
        RunOutcome o1 = run_tile(st, 326776, 640, 2, 2, true, true, arm, clean, ws, true);
        check(o1.status_ok, "split ignore tile1 clean");
        Inject mut;
        mut.split_fail_stage = 1;
        mut.ignore_split_status = true;
        RunOutcome o2 = run_tile(st, 327416, 640, 2, 2, true, true, arm, mut, ws, false);
        print_outcome("split_status_ignored_mutation", arm, o2);
        check(o2.prep_ok && o2.build_failed && o2.consumer_calls > 0 && o2.consume.has_stale,
              "ignored split status stale read");
        check(o2.consume.first.row == 327416 && o2.consume.first.col == 0 &&
                  o2.event == "callback_wrong_continuation",
              "ignored split wrong continuation row0 col0");
    }
}

void run_changed_rank() {
    // rank 0/1/2 eligible -> distributed disables split -> C20 rolling; rank3 -> split.
    for (uint32_t rank : {0u, 1u, 2u, 3u}) {
        for (Arm arm : {kOriginal, kC19, kC20}) {
            LayerState st(2, 2, 327416);
            Workspace ws;
            Inject inj;
            inj.idx_src = true;
            inj.rank = rank;
            RunOutcome o = run_tile(st, 327416, 640, 2, 2, true, true, arm, inj, ws, true);
            char name[64];
            std::snprintf(name, sizeof(name), "rank%u_route_change", rank);
            print_outcome(name, arm, o);
            check(o.prep_ok && o.status_ok && o.device_error == 0 && !o.consume.has_stale &&
                      !o.consume.has_range_error,
                  "rank route clean");
            if (rank < 3 && arm == kC20)
                check(o.route.roll && !o.route.split, "rank<3 C20 rolling route");
            if (rank == 3 && arm != kOriginal)
                check(o.route.split && !o.route.roll, "rank3 split route");
            if (rank == 0)
                check(o.event == "callback_ok" && o.callback_emitted, "rank0 callback_ok");
            else
                check(o.event == "callback_suppressed_by_rank" && !o.callback_emitted,
                      "nonzero rank callback suppressed by rank");
        }
    }
    // rank1 with missed second launch still detects stale read, callback rank-suppressed.
    {
        LayerState st(1, kSource20, 405504);
        Workspace ws;
        Inject inj;
        inj.rank = 1;
        inj.miss_chunk = 1;
        RunOutcome o = run_tile(st, 405504, 512, 1, kSource20, true, true, kC20, inj, ws, true);
        print_outcome("rank1_missed_second_launch", kC20, o);
        check(o.consume.has_stale && o.consume.first.row == 405504 + 64,
              "rank1 missed stale read");
        check(o.event == "callback_suppressed_by_rank" && !o.callback_emitted,
              "rank1 callback suppressed by rank not status");
    }
}

void run_one_past_end() {
    // Consumer index == n (one past p.n): attention_index/visible rejects before any read.
    for (Arm arm : {kOriginal, kC19, kC20}) {
        LayerState st(1, kSource20, 405504);
        Workspace ws;
        Inject inj;
        inj.corrupt_index_n_chunk = 0;
        RunOutcome o = run_tile(st, 405504, 512, 1, kSource20, true, true, arm, inj, ws, true);
        print_outcome("one_past_end_index_n", arm, o);
        check(o.prep_ok && o.status_ok && o.consume.has_range_error &&
                  o.consume.range_row == 405504 && o.consume.range_col == 0,
              "one-past-end range reject row0 col0");
        check(!o.consume.has_stale && o.consume.visible_reads == 0,
              "one-past-end no physical read");
        check(o.device_error == kErrInvalidArgument &&
                  o.event == "callback_suppressed_by_status" && !o.callback_emitted,
              "one-past-end suppressed callback");
    }
    // Window wrap mutation omits wrap subtraction: base+col==191 one past window region.
    for (Arm arm : {kC20}) {
        LayerState st(1, kSource20, 405504);
        Workspace ws;
        Inject inj;
        inj.no_wrap_mutation = true;
        RunOutcome o = run_tile(st, 405504, 512, 1, kSource20, true, true, arm, inj, ws, true);
        print_outcome("one_past_window_wrap_mutation", arm, o);
        check(o.prep_ok && o.status_ok && o.consume.has_stale,
              "no-wrap mutation stale detected");
        check(o.consume.first.row == 405504 && o.consume.first.col == 116 &&
                  o.consume.first.raw_index == 191 && o.consume.first.expected_index == 0,
              "no-wrap first stale at base75+col116=191");
        check(o.event == "callback_wrong_continuation", "no-wrap wrong continuation");
    }
}

void run_corrupted_equal_bytes() {
    for (Arm arm : {kOriginal, kC19, kC20}) {
        LayerState clean_st(1, kSource20, 405504);
        Workspace clean_ws;
        Inject clean;
        RunOutcome base = run_tile(clean_st, 405504, 512, 1, kSource20, true, true, arm, clean,
                                   clean_ws, true);
        check(base.status_ok && !base.consume.has_stale, "corrupt baseline clean");
        LayerState st(1, kSource20, 405504);
        Workspace ws;
        Inject inj;
        inj.corrupt_chunk = 0;
        inj.corrupt_word = 7;
        inj.stop_on_first = false;
        RunOutcome o = run_tile(st, 405504, 512, 1, kSource20, true, true, arm, inj, ws, true);
        print_outcome("corrupted_equal_bytes", arm, o);
        check(o.window_writes == base.window_writes && o.pick_writes == base.pick_writes &&
                  o.map_writes == base.map_writes && o.kv_write_bytes == base.kv_write_bytes &&
                  o.page_rows_written == base.page_rows_written &&
                  o.page_write_bytes == base.page_write_bytes,
              "corrupt equal byte/row counters");
        check(o.consume.has_stale && o.consume.first.why == "content_mismatch" &&
                  o.consume.first.word == 7 && o.consume.first.row == 405504 &&
                  o.consume.first.col == 0,
              "corrupt content mismatch word 7");
        check(o.event == "callback_wrong_continuation", "corrupt wrong continuation");
    }
}

void run_checked_mutations() {
    // roll190 cap mutation on span-191 rolling chunk: alias collision and slot mismatch.
    for (Arm arm : {kC20}) {
        LayerState st(1, kSource20, 405504);
        Workspace ws;
        Inject inj;
        inj.cap = 190;
        RunOutcome o = run_tile(st, 405504, 512, 1, kSource20, true, true, arm, inj, ws, true);
        print_outcome("roll190_mutation", arm, o);
        check(o.prep_ok && o.alias_collisions == 1 && o.consume.has_stale,
              "roll190 alias and stale detected");
        check(o.consume.first.row == 405504 && o.consume.first.col == 0 &&
                  o.consume.first.why == "provenance_mismatch",
              "roll190 first stale alias row0 col0");
        check(o.event == "callback_wrong_continuation", "roll190 wrong continuation");
    }
}

} // namespace

int main() {
    bool ok = test_codec();
    run_clean_controls();
    run_missed_second_chunk();
    run_nonmatching_tail_missed();
    run_two_4096_tiles();
    run_split_delayed_failure();
    run_changed_rank();
    run_one_past_end();
    run_corrupted_equal_bytes();
    run_checked_mutations();
    std::printf("RESULT checks=%llu fails=%llu %s\n", (unsigned long long)g_checks,
                (unsigned long long)g_fails, (ok && g_fails == 0) ? "PASS" : "FAIL");
    return (ok && g_fails == 0) ? 0 : 1;
}


