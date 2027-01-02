// A85 host test: real pinned pages.hpp/selection.hpp + extracted launch/guard.
#include "halomesh_kernels.h"
#include "pages.hpp"
#include "selection.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

using namespace hm;

// Exact host helpers from pinned hip/common.hpp.
static inline bool aligned(const void *p, unsigned n = 16) {
    return p && (reinterpret_cast<uintptr_t>(p) & (n - 1)) == 0;
}
static inline bool overlaps(const void *a, size_t an, const void *b, size_t bn) {
    if (!a || !b || !an || !bn) return false;
    uintptr_t x = uintptr_t(a), y = uintptr_t(b);
    return x < y ? y - x < an : x - y < bn;
}
static inline bool valid(hm_context c) { return aligned(c.device_error, 4); }
static inline int stream(hm_context) { return 0; }
static inline hm_status_t launched() { return HM_OK; }
struct dim3 { unsigned x, y, z; dim3(unsigned a = 1, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {} };

struct SlotModel { uint8_t kind = 0; };
struct PlanModel { std::vector<SlotModel> slots; };
struct GuardEngine { GuardEngine *owner = nullptr; PlanModel plan; };

struct Launch {
    std::string kind;
    unsigned rows_arg = 0, tile_rows = 0, grid_x = 0, grid_y = 0, m = 0, n = 0;
    bool compact = false, emit = false, shared = false, minw10 = false;
};
static std::vector<Launch> g_launches;
template <unsigned Rows, bool Compact, bool Emit, unsigned MinWaves, bool Shared>
static hm_status_t record_tile(hm_index p, dim3 g) {
    g_launches.push_back({"tile", Rows, Rows, g.x, g.y, p.m, p.n, Compact, Emit, Shared,
                          MinWaves == 10});
    return HM_OK;
}
static hm_status_t record_iu8(hm_index p, unsigned rows, unsigned width) {
    (void)width;
    g_launches.push_back({"iu8", rows, 0, 0, 0, p.m, p.n, false, false, false, false});
    return HM_OK;
}
#include "extracted.inc"

static unsigned failures = 0;
#define CHECK(x) do { if (!(x)) { \
    std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failures; \
    if (failures > 30) std::exit(1); } } while (0)

static unsigned istride(unsigned n, unsigned cr) { return (n * cr + 127u) / 128u; }
static unsigned qtile(unsigned m, bool compact = false) {
    if (!compact) return m <= 4 ? 4 : m <= 8 ? 8 : 16;
    return m <= 4 ? 4 : m < 16 ? 8 : 16;
}

struct Buf {
    uint8_t *p = nullptr;
    explicit Buf(size_t n) {
        void *q = nullptr;
        if (posix_memalign(&q, 64, std::max<size_t>(n, 64))) std::abort();
        p = static_cast<uint8_t *>(q);
        std::memset(p, 0, std::max<size_t>(n, 64));
    }
    ~Buf() { std::free(p); }
    Buf(const Buf &) = delete;
};

struct Ctx {
    Buf arena{160u << 20};
    uint8_t *base = arena.p;
    // All b-pointers >= 80 MiB; maxima range max tested 64 MiB (m=1024,n=131073).
    uint8_t *q = base + (80u << 20);
    uint8_t *weights = base + (88u << 20);
    uint32_t *lengths = reinterpret_cast<uint32_t *>(base + (92u << 20));
    float *logits = reinterpret_cast<float *>(base + (96u << 20));
    uint32_t *table = reinterpret_cast<uint32_t *>(base + (104u << 20));
    uint8_t *kdata = base + (112u << 20);  // 112..150 MiB
    uint8_t *cand = base + (152u << 20);
    uint32_t *cand_ids = reinterpret_cast<uint32_t *>(base + (152u << 20));
    uint32_t *maxima = reinterpret_cast<uint32_t *>(base); // refilled per test
    uint32_t err = 0;
    hm_kv_pages pages{};
    hm_index make(unsigned m = 4, unsigned n = 641, unsigned src = HM_SOURCE_20,
                  unsigned stride = 12, unsigned page_count = 8) {
        pages = {kdata, table, stride, page_count, src};
        hm_index p{};
        p.q = q; p.weights = reinterpret_cast<const float *>(weights);
        p.lengths = lengths; p.logits = logits;
        p.m = m; p.n = n; p.pages = pages; p.candidate_ids = nullptr;
        for (unsigned i = 0; i < m; ++i) lengths[i] = n;
        for (unsigned i = 0; i < std::max(m, 1u) * 32; ++i)
            reinterpret_cast<float *>(weights)[i] = 0.03f;
        return p;
    }
    hm_context ctx() { return hm_context{nullptr, &err}; }
};

static void test_dispatch_validation() {
    Ctx c;
    // m=1..65535 exact tile dispatch for shared path (n=65 so maxima bytes <= 2.4MB).
    hm_index ps = c.make(1, 65);
    for (unsigned m = 1; m <= 65535; ++m) {
        ps.m = m;
        for (unsigned i = 0; i < m && i < 16; ++i) c.lengths[i] = 65;
        if (m > 16) c.lengths[0] = 65;
        g_launches.clear();
        hm_status_t st = hm_index_iu8_shared_with_maxima(c.ctx(), ps, c.maxima);
        CHECK(st == HM_OK);
        CHECK(g_launches.size() == 1);
        if (g_launches.size() != 1) return;
        const auto &L = g_launches[0];
        unsigned rows = qtile(m, false);
        CHECK(L.kind == "tile" && L.shared && L.emit && !L.compact);
        CHECK(L.rows_arg == rows);
        CHECK(L.grid_x == (65u + 63u) / 64u);
        CHECK(L.grid_y == (m + rows - 1u) / rows);
        CHECK(L.m == m && L.n == 65);
        if (rows == 16) CHECK(L.minw10 == false); else CHECK(L.minw10 == true);
    }
    // m=1..1024 with_maxima stays Shared=false; hm_index_iu8 m=1 -> iu8.
    for (unsigned m : {1u, 2u, 3u, 4u, 5u, 8u, 9u, 15u, 16u, 17u, 31u, 32u, 64u, 257u, 1024u}) {
        for (unsigned n : {1u, 65u, 641u, 4096u, 131073u}) {
            auto pp = c.make(m, n, HM_SOURCE_20, 12, 8);
            g_launches.clear();
            CHECK(hm_index_iu8_with_maxima(c.ctx(), pp, c.maxima) == HM_OK);
            CHECK(g_launches.size() == 1 && !g_launches[0].shared && g_launches[0].emit &&
                  !g_launches[0].compact);
            if (!g_launches.empty()) {
                unsigned rows = qtile(m);
                CHECK(g_launches[0].rows_arg == rows);
                CHECK(g_launches[0].grid_x == (n + 63u) / 64u);
                CHECK(g_launches[0].grid_y == (m + rows - 1u) / rows);
            }
            g_launches.clear();
            CHECK(hm_index_iu8_shared_with_maxima(c.ctx(), pp, c.maxima) == HM_OK);
            CHECK(g_launches.size() == 1 && g_launches[0].shared && g_launches[0].emit &&
                  !g_launches[0].compact);
            if (!g_launches.empty()) {
                unsigned rows = qtile(m);
                CHECK(g_launches[0].rows_arg == rows);
                CHECK(g_launches[0].grid_x == (n + 63u) / 64u);
                CHECK(g_launches[0].grid_y == (m + rows - 1u) / rows);
            }
        }
    }
    {
        auto pp = c.make(1, 65, HM_SOURCE_20, 1, 8);
        g_launches.clear();
        CHECK(hm_index_iu8(c.ctx(), pp) == HM_OK);
        CHECK(g_launches.size() == 1 && g_launches[0].kind == "iu8" && g_launches[0].rows_arg == 1);
        g_launches.clear();
        CHECK(hm_index_iu8_with_maxima(c.ctx(), pp, c.maxima) == HM_OK);
        CHECK(g_launches.size() == 1 && g_launches[0].kind == "tile" &&
              g_launches[0].rows_arg == 4 && !g_launches[0].shared);
    }
    // Validation negatives (host reject, zero queued launches).
    uint32_t alignbuf[64];
    uint32_t *aligned_max = alignbuf + 4;
    auto rejects = [&](auto fn, const char *why) {
        g_launches.clear();
        auto st = fn();
        if (!(st == HM_INVALID_ARGUMENT && g_launches.empty())) {
            std::fprintf(stderr, "FAIL reject %s st=%d launches=%zu\n", why, int(st),
                         g_launches.size());
            ++failures;
        }
    };
    {
        auto good = c.make(4, 641, HM_SOURCE_20, 12, 8);
        good.pages.table = c.table;
        rejects([&] { auto p = good; p.keys = c.q; return hm_index_iu8_shared_with_maxima(c.ctx(), p, aligned_max); }, "keys");
        rejects([&] { auto p = good; p.candidates = c.cand; return hm_index_iu8_shared_with_maxima(c.ctx(), p, aligned_max); }, "candidates");
        rejects([&] { auto p = good; p.candidate_ids = c.cand_ids; return hm_index_iu8_shared_with_maxima(c.ctx(), p, aligned_max); }, "candidate_ids");
        rejects([&] { return hm_index_iu8_shared_with_maxima(c.ctx(), good, nullptr); }, "null maxima");
        rejects([&] { return hm_index_iu8_shared_with_maxima(c.ctx(), good, reinterpret_cast<uint32_t *>(c.q + 2)); }, "unaligned maxima");
        rejects([&] { auto p = good; p.q = c.q + 1; return hm_index_iu8_shared_with_maxima(c.ctx(), p, aligned_max); }, "q align");
        rejects([&] { auto p = good; p.weights = reinterpret_cast<const float *>(c.weights + 2); return hm_index_iu8_shared_with_maxima(c.ctx(), p, aligned_max); }, "weights align");
        rejects([&] { auto p = good; p.lengths = reinterpret_cast<const uint32_t *>(reinterpret_cast<const uint8_t *>(c.lengths) + 2); return hm_index_iu8_shared_with_maxima(c.ctx(), p, aligned_max); }, "lengths align");
        rejects([&] { auto p = good; p.logits = reinterpret_cast<float *>(reinterpret_cast<uint8_t *>(c.logits) + 2); return hm_index_iu8_shared_with_maxima(c.ctx(), p, aligned_max); }, "logits align");
        rejects([&] { auto p = good; p.m = 0; return hm_index_iu8_shared_with_maxima(c.ctx(), p, aligned_max); }, "m0");
        rejects([&] { auto p = good; p.m = 65536; return hm_index_iu8_shared_with_maxima(c.ctx(), p, aligned_max); }, "m65536");
        rejects([&] { auto p = good; p.n = 0; return hm_index_iu8_shared_with_maxima(c.ctx(), p, aligned_max); }, "n0");
        rejects([&] { auto p = good; p.n = HM_CONTEXT_MAX + 1; return hm_index_iu8_shared_with_maxima(c.ctx(), p, aligned_max); }, "nmax+1");
        rejects([&] { auto p = good; p.pages.data = nullptr; return hm_index_iu8_shared_with_maxima(c.ctx(), p, aligned_max); }, "data null");
        rejects([&] { auto p = good; p.pages.data = c.kdata + 1; return hm_index_iu8_shared_with_maxima(c.ctx(), p, aligned_max); }, "data align");
        rejects([&] { auto p = good; p.pages.table = nullptr; return hm_index_iu8_shared_with_maxima(c.ctx(), p, aligned_max); }, "table null");
        rejects([&] { auto p = good; p.pages.table = reinterpret_cast<const uint32_t *>(c.table + 0) + 0; p.pages.table = reinterpret_cast<const uint32_t *>(reinterpret_cast<const uint8_t *>(c.table) + 2); return hm_index_iu8_shared_with_maxima(c.ctx(), p, aligned_max); }, "table align");
        rejects([&] { auto p = good; p.pages.table_stride = 0; return hm_index_iu8_shared_with_maxima(c.ctx(), p, aligned_max); }, "stride0");
        rejects([&] { auto p = good; p.pages.page_count = 0; return hm_index_iu8_shared_with_maxima(c.ctx(), p, aligned_max); }, "pages0");
        rejects([&] { auto p = good; p.pages.source = 4; return hm_index_iu8_shared_with_maxima(c.ctx(), p, aligned_max); }, "source4");
        rejects([&] { auto p = good; p.pages.source = HM_SOURCE_2; p.n = HM_CONTEXT_MAX / 2 + 1; return hm_index_iu8_shared_with_maxima(c.ctx(), p, aligned_max); }, "n>ctx/ratio");
        rejects([&] { auto p = good; p.pages.source = HM_SOURCE_20; p.n = HM_CONTEXT_MAX + 1; return hm_index_iu8_shared_with_maxima(c.ctx(), p, aligned_max); }, "n>ctx");
        hm_context badc{nullptr, nullptr};
        rejects([&] { return hm_index_iu8_shared_with_maxima(badc, good, aligned_max); }, "ctx null");
        // valid upper bounds accepted
        g_launches.clear();
        auto p = good; p.pages.source = HM_SOURCE_2; p.n = HM_CONTEXT_MAX / 2; p.pages.table_stride = 8192;
        CHECK(hm_index_iu8_shared_with_maxima(c.ctx(), p, aligned_max) == HM_OK);
        CHECK(g_launches.size() == 1 && g_launches[0].grid_x == (p.n + 63u) / 64u);
        g_launches.clear();
        p = good; p.pages.source = HM_SOURCE_20; p.n = HM_CONTEXT_MAX; p.pages.table_stride = 8192;
        CHECK(hm_index_iu8_shared_with_maxima(c.ctx(), p, aligned_max) == HM_OK);
        CHECK(g_launches.size() == 1);
    }
    std::printf("PASS dispatch+validation: all m=1..65535 shared Rows/Shared/grid; negatives rejected\n");
}

// Overlap predicate boundary controls using the extracted launch_index.
static void test_overlap_boundaries() {
    Ctx c;
    // m=4,n=641 => maxima bytes=4*81*4=1296; stride=3 row0=12 words, rows=48 bytes.
    auto p = c.make(4, 641, HM_SOURCE_20, 3, 8);
    const size_t mb = 4 * 81 * 4;
    uint8_t *T = c.arena.p + (40u << 20);
    auto setup = [&]() {
        p = c.make(4, 641, HM_SOURCE_20, 3, 8);
        p.q = c.arena.p + (44u << 20);
        p.weights = reinterpret_cast<const float *>(c.arena.p + (48u << 20));
        p.lengths = reinterpret_cast<const uint32_t *>(c.arena.p + (52u << 20));
        p.logits = reinterpret_cast<float *>(c.arena.p + (56u << 20));
        p.pages.data = c.arena.p + (60u << 20);
        p.pages.table = reinterpret_cast<const uint32_t *>(T);
        for (unsigned i = 0; i < 4; ++i) const_cast<uint32_t *>(p.lengths)[i] = 641;
    };
    auto run = [&](uint32_t *maxima, bool shared_want, hm_status_t expect, const char *why) {
        setup();
        g_launches.clear();
        auto st = shared_want ? hm_index_iu8_shared_with_maxima(c.ctx(), p, maxima)
                              : hm_index_iu8_with_maxima(c.ctx(), p, maxima);
        if (st != expect) {
            std::fprintf(stderr, "FAIL alias %s shared=%d got=%d want=%d\n", why,
                         int(shared_want), int(st), int(expect));
            ++failures;
        }
    };
    // t = T, row0 = 3 words (12B), m rows = 48B, maxima bytes = 1296.
    run(reinterpret_cast<uint32_t *>(T - mb), true, HM_OK, "shared touch before row0");
    run(reinterpret_cast<uint32_t *>(T - mb), false, HM_OK, "base touch before row0");
    run(reinterpret_cast<uint32_t *>(T - mb + 4), true, HM_INVALID_ARGUMENT, "shared 4B into row0");
    run(reinterpret_cast<uint32_t *>(T - mb + 4), false, HM_INVALID_ARGUMENT, "base 4B into row0");
    run(reinterpret_cast<uint32_t *>(T - 4), true, HM_INVALID_ARGUMENT, "shared T-4");
    run(reinterpret_cast<uint32_t *>(T), true, HM_INVALID_ARGUMENT, "shared T");
    run(reinterpret_cast<uint32_t *>(T + 8), true, HM_INVALID_ARGUMENT, "shared row0+8");
    run(reinterpret_cast<uint32_t *>(T + 12), true, HM_OK, "shared starts row1");
    run(reinterpret_cast<uint32_t *>(T + 12), false, HM_INVALID_ARGUMENT, "base starts row1");
    run(reinterpret_cast<uint32_t *>(T + 44), true, HM_OK, "shared starts row3 tail");
    run(reinterpret_cast<uint32_t *>(T + 44), false, HM_INVALID_ARGUMENT, "base starts row3 tail");
    run(reinterpret_cast<uint32_t *>(T + 48), true, HM_OK, "shared starts row4");
    run(reinterpret_cast<uint32_t *>(T + 48), false, HM_OK, "base starts row4");
    {
        setup();
        auto p1 = p; p1.m = 1;
        g_launches.clear();
        CHECK(hm_index_iu8_shared_with_maxima(c.ctx(), p1, reinterpret_cast<uint32_t *>(T + 12)) == HM_OK);
        g_launches.clear();
        CHECK(hm_index_iu8_with_maxima(c.ctx(), p1, reinterpret_cast<uint32_t *>(T + 12)) == HM_OK);
    }
    // Overlap with q/weights/lengths/logits/pages.data exactly at end accepted, 4B in rejected.
    auto test_region = [&](auto setter, size_t bytes, const char *name) {
        (void)name;
        uint8_t *R = c.arena.p + (64u << 20);
        p = c.make(4, 641, HM_SOURCE_20, 3, 8);
        p.pages.table = reinterpret_cast<const uint32_t *>(T);
        for (unsigned i = 0; i < 4; ++i) const_cast<uint32_t *>(p.lengths)[i] = 641;
        setter(R);
        g_launches.clear();
        CHECK(hm_index_iu8_shared_with_maxima(c.ctx(), p, reinterpret_cast<uint32_t *>(R + bytes)) == HM_OK);
        if (bytes > 4) {
            g_launches.clear();
            CHECK(hm_index_iu8_shared_with_maxima(c.ctx(), p, reinterpret_cast<uint32_t *>(R + 4)) == HM_INVALID_ARGUMENT);
        }
    };
    test_region([&](uint8_t *R) { p.q = R; }, 4 * 32 * 68, "q");
    test_region([&](uint8_t *R) { p.weights = reinterpret_cast<const float *>(R); }, 4 * 32 * 4, "weights");
    test_region([&](uint8_t *R) { p.lengths = reinterpret_cast<const uint32_t *>(R); }, 4 * 4, "lengths");
    test_region([&](uint8_t *R) { p.logits = reinterpret_cast<float *>(R); }, 4 * 641 * 4, "logits");
    test_region([&](uint8_t *R) { p.pages.data = R; }, 8u * HM_KV_PAGE_BYTES, "pagedata");
    std::printf("PASS overlap/alias boundaries: row0 exact / row1 m-dependent / data,q,w,len,logits touch=accept,4B=reject\n");
}

// Real locate + base tmp replication vs shared row0, all reachable tiles/keys.
static void test_locate_equivalence() {
    std::mt19937 rng(85);
    unsigned long long checks = 0, invalid_hits = 0, mixed_diff = 0;
    const unsigned padsrc[4] = {0, 1, 2, 3};
    for (unsigned cr : {2u, 1u}) {
        for (unsigned si = 0; si < 4; ++si) {
            unsigned src = padsrc[si];
            unsigned ratio = src == HM_SOURCE_20 ? 1 : 2;
            if ((cr == 2 && ratio != 2) || (cr == 1 && ratio != 1)) continue; // callsite pairs
            for (unsigned n : {1u, 7u, 63u, 64u, 65u, 127u, 128u, 129u, 257u, 512u, 513u, 641u, 1024u, 4096u, 4097u}) {
                for (unsigned m : {1u, 2u, 4u, 5u, 8u, 9u, 15u, 16u, 17u, 32u, 33u}) {
                    unsigned stride = istride(n, cr);
                    unsigned page_count = 17;
                    Buf pool(page_count * HM_KV_PAGE_BYTES);
                    for (size_t i = 0; i < page_count * HM_KV_PAGE_BYTES; ++i)
                        pool.p[i] = uint8_t(i * 131u + 7u);
                    std::vector<uint32_t> orig(m * stride);
                    for (unsigned r = 0; r < m; ++r)
                        for (unsigned c = 0; c < stride; ++c) {
                            unsigned mode = rng() % 10;
                            orig[r * stride + c] = mode == 0 ? UINT32_MAX
                                                   : mode == 1 ? page_count + (rng() % 5)
                                                   : mode == 2 ? 0u
                                                   : rng() % page_count;
                        }
                    // Adversarial: make row0 mostly valid with controlled invalids.
                    for (unsigned c = 0; c < stride; ++c) {
                        if (c == stride / 2 && stride > 1) orig[c] = page_count; // invalid in row0
                        else if (c + 1 == stride && c > 0) orig[c] = page_count - 1;
                        else orig[c] = (c * 5 + 3) % page_count;
                    }
                    std::vector<uint32_t> tmp(m * stride, 0xdeadbeefu);
                    // Exact runtime_ops.hip k_table_fill: dst row r [0,stride) = src row0 [0,stride)
                    for (unsigned r = 0; r < m; ++r)
                        for (unsigned c = 0; c < stride; ++c) tmp[r * stride + c] = orig[c];
                    hm_kv_pages pb{pool.p, tmp.data(), stride, page_count, src};
                    hm_kv_pages psh{pool.p, orig.data(), stride, page_count, src};
                    unsigned rows_per_page = HM_PAGE_TOKENS / ratio;
                    std::vector<unsigned> lens(m);
                    for (unsigned r = 0; r < m; ++r) {
                        unsigned edge[] = {0u, 1u, n, n > 1 ? n - 1 : 0u,
                                           std::min(n, 63u + (r * 37) % 128),
                                           (unsigned)(rng() % (n + 1))};
                        lens[r] = edge[r % 6];
                    }
                    for (unsigned r = 0; r < m; ++r) {
                        // Compare orig row r vs row0 (negative control for shared row0 choice).
                        for (unsigned grp = 0; grp < n; grp += 64) {
                            PageRow o0{}, orow{};
                            bool b0 = locate(psh, 0, grp, o0);
                            bool br = locate(hm_kv_pages{pool.p, orig.data(), stride, page_count, src}, r, grp, orow);
                            if (b0 && br && (o0.key != orow.key)) ++mixed_diff;
                        }
                        for (unsigned start = 0; start < lens[r]; start += 64) {
                            PageRow base_row, shared_row;
                            bool bb = locate(pb, r, start, base_row);
                            bool bs = locate(psh, 0, start, shared_row);
                            CHECK(bb == bs);
                            ++checks;
                            if (!bb) { ++invalid_hits; continue; }
                            CHECK(base_row.latent == shared_row.latent && base_row.key == shared_row.key);
                            // 64-key slice must not cross logical page; then +off*68 is exact.
                            unsigned lg0 = start / rows_per_page;
                            unsigned lg_end = std::min(start + 63u, n - 1u) / rows_per_page;
                            if (start + 63u < n) CHECK(lg0 == lg_end); else CHECK(lg0 == lg_end);
                            unsigned span = std::min(64u, std::min(lens[r], n) - start);
                            for (unsigned off = 0; off < span; ++off) {
                                CHECK(base_row.key + off * HM_KEY_BYTES ==
                                      shared_row.key + off * HM_KEY_BYTES);
                                CHECK(base_row.latent + off * HM_KEY_BYTES <
                                      size_t(page_count) * HM_KV_PAGE_BYTES);
                                ++checks;
                            }
                        }
                    }
                    // Adversarial invalid in row0: both reject at tile containing it, and at start if entry invalid.
                    for (unsigned start = 0; start < n; start += 64) {
                        unsigned logical = start / rows_per_page;
                        if (logical >= stride) continue;
                        unsigned v = orig[logical];
                        bool validpage = v < page_count;
                        PageRow a{}, b{};
                        bool ba = locate(pb, 0, start, a);
                        bool bs = locate(psh, 0, start, b);
                        CHECK(ba == validpage && bs == validpage);
                        if (validpage) CHECK(a.key == b.key && a.latent == b.latent);
                        if (!validpage) ++invalid_hits;
                    }
                }
            }
        }
    }
    // Larger boundary n / m samples with full stride check (callsite cr pairs).
    for (auto [src, cr] : {std::pair<unsigned, unsigned>{HM_SOURCE_2, 2}, {HM_SOURCE_20, 1}}) {
        for (unsigned n : {16385u, 65536u, 131071u, 131072u, 131073u, 524288u, 1048576u}) {
            if (cr == 2 && n > HM_CONTEXT_MAX / 2) continue;
            unsigned stride = istride(n, cr);
            unsigned ratio = src == HM_SOURCE_20 ? 1 : 2;
            unsigned rpp = HM_PAGE_TOKENS / ratio;
            CHECK(stride <= 8192u);
            CHECK((n - 1) / rpp < stride);
            CHECK((n - 1) / rpp < (unsigned)(HM_CONTEXT_MAX / HM_PAGE_TOKENS));
            for (unsigned m : {1u, 4u, 8u, 9u, 16u, 17u, 64u}) {
                Buf pool(4 * HM_KV_PAGE_BYTES);
                std::vector<uint32_t> orig(m * stride), tmp(m * stride);
                for (unsigned r = 0; r < m; ++r)
                    for (unsigned c = 0; c < stride; ++c)
                        orig[r * stride + c] = (c + r * 3) % 4;
                for (unsigned r = 0; r < m; ++r)
                    for (unsigned c = 0; c < stride; ++c) tmp[r * stride + c] = orig[c];
                hm_kv_pages pb{pool.p, tmp.data(), stride, 4, src};
                hm_kv_pages psh{pool.p, orig.data(), stride, 4, src};
                for (unsigned r : {0u, 1u, m - 1u}) {
                    if (r >= m) continue;
                    for (unsigned start = 0; start < n; start += 64) {
                        PageRow a{}, b{};
                        bool ba = locate(pb, r, start, a);
                        bool bs = locate(psh, 0, start, b);
                        CHECK(ba == bs);
                        if (ba) CHECK(a.key == b.key && a.latent == b.latent);
                        ++checks;
                    }
                    // highest reachable group with full length
                    PageRow a{}, b{};
                    unsigned last = ((n - 1) / 64) * 64;
                    unsigned grp = std::min(last, n - 1);
                    CHECK(locate(pb, r, grp, a) == locate(psh, 0, grp, b));
                    if (a.key) CHECK(a.key == b.key);
                }
            }
        }
    }

    // Adversarial short table_stride control: reachable logical >= stride must reject identically.
    {
        Buf pool(2 * HM_KV_PAGE_BYTES);
        uint32_t t0[1] = {1}; // valid page 1 at logical 0 only
        hm_kv_pages psh{pool.p, t0, 1, 2, HM_SOURCE_20};
        uint32_t tmp[1] = {1};
        hm_kv_pages pb{pool.p, tmp, 1, 2, HM_SOURCE_20};
        PageRow a{}, b{};
        CHECK(locate(pb, 0, 0, a) && locate(psh, 0, 0, b));
        CHECK(a.key == b.key && a.latent == b.latent);
        CHECK(!locate(pb, 0, 128, a) && !locate(psh, 0, 128, b)); // logical 1 >= stride 1
        t0[0] = 2; tmp[0] = 2; // page_count boundary: invalid (page_count=2)
        CHECK(!locate(pb, 0, 0, a) && !locate(psh, 0, 0, b));
        t0[0] = 1; tmp[0] = 1;
        CHECK(locate(pb, 0, 0, a) == locate(psh, 0, 0, b));
        ++invalid_hits;
    }
    // Negative control must have observed differing row-r tables ignored by base copy.
    CHECK(mixed_diff > 0);
    std::printf("PASS locate equivalence: %llu address compares, %llu invalid-page hits, mixed-row diff control=%llu\n",
                checks, invalid_hits, mixed_diff);
}

// Bit-exact CPU tile score: base copied tmp rows vs shared row0.
static float tile_score(hm_kv_pages pg, unsigned row, unsigned qr, const uint8_t *q,
                        const float *w, unsigned pos, bool *bad) {
    PageRow pr{};
    if (!locate(pg, row, pos, pr)) { *bad = true; return -INFINITY; }
    const uint8_t *key = pg.data + pr.key;
    const uint8_t *qp = q + size_t(qr) * 32 * HM_KEY_BYTES;
    float total = 0.f;
    for (unsigned group = 0; group < 2; ++group) {
        float sum[8]{};
        unsigned head = group * 16;
        for (unsigned b = 0; b < 4; ++b) {
            int d[8]{};
            // same 4*8*16 head/channel accumulation shape as index_tile
            for (unsigned h = 0; h < 16; ++h) {
                int acc = 0;
                for (unsigned j = 0; j < 8; ++j)
                    acc += int(int8_t(qp[(head + h) * 68 + b * 8 + j])) *
                           int(int8_t(key[b * 8 + j]));
                d[h / 2] += acc;
            }
            float qs = float(int8_t(qp[head * 68 + 64 + b])) * 0.25f;
            float ks = float(int8_t(key[64 + b]));
            for (unsigned i = 0; i < 8; ++i) sum[i] += float(d[i]) * qs * ks;
        }
        for (unsigned i = 0; i < 8; ++i)
            total += fmaxf(sum[i], 0.f) * w[qr * 32 + head + i];
    }
    return total;
}
static void test_score_bit_exact() {
    std::mt19937 rng(1585);
    unsigned long long cmp = 0, bads = 0;
    for (auto [src, cr] : {std::pair<unsigned, unsigned>{HM_SOURCE_2, 2}, {HM_SOURCE_20, 1}}) {
        unsigned n = 707; // crosses tiles
        unsigned m = 17;
        unsigned stride = istride(n, cr);
        unsigned page_count = 13;
        Buf pool(page_count * HM_KV_PAGE_BYTES);
        for (size_t i = 0; i < page_count * HM_KV_PAGE_BYTES; ++i) pool.p[i] = uint8_t(rng());
        std::vector<uint8_t> q(m * 32 * 68);
        for (auto &v : q) v = uint8_t(rng());
        std::vector<float> w(m * 32);
        for (auto &v : w) v = float(int(rng() % 65) - 32) / 64.f;
        std::vector<uint32_t> orig(m * stride), tmp(m * stride);
        for (unsigned r = 0; r < m; ++r)
            for (unsigned c = 0; c < stride; ++c) orig[r * stride + c] = (rng() % (page_count + 1));
        for (unsigned c = 0; c < stride; ++c) orig[c] = (c * 7 + 1) % page_count;
        for (unsigned c = 5; c < stride; c += 11) orig[c] = UINT32_MAX;
        for (unsigned r = 0; r < m; ++r)
            for (unsigned c = 0; c < stride; ++c) tmp[r * stride + c] = orig[c];
        hm_kv_pages pb{pool.p, tmp.data(), stride, page_count, src};
        hm_kv_pages psh{pool.p, orig.data(), stride, page_count, src};
        std::vector<unsigned> lens(m);
        for (unsigned r = 0; r < m; ++r) lens[r] = (r * 97) % (n + 1);
        for (unsigned r = 0; r < m; ++r) {
            std::vector<float> sb, ss;
            unsigned nb = 0, ns = 0;
            for (unsigned pos = 0; pos < n; ++pos) {
                bool bb = false, bs = false;
                float vb = pos < lens[r] ? tile_score(pb, r, r, q.data(), w.data(), pos, &bb) : -INFINITY;
                float vs = pos < lens[r] ? tile_score(psh, 0, r, q.data(), w.data(), pos, &bs) : -INFINITY;
                CHECK(bb == bs);
                if (bb) ++nb;
                if (bs) ++ns;
                // NaN/-0 payload control: compare bits.
                uint32_t ub, us;
                std::memcpy(&ub, &vb, 4); std::memcpy(&us, &vs, 4);
                CHECK(ub == us);
                ++cmp;
            }
            bads += nb;
            CHECK(nb == ns);
            (void)sb; (void)ss;
        }
    }
    std::printf("PASS score bit-exact base(tmp rows) vs shared(row0): %llu floats, invalid-page rejects=%llu\n",
                cmp, bads);
}

static void test_guard_and_stride() {
    // Guard truth table from extracted forward.cpp expression.
    for (int batch = 0; batch < 2; ++batch)
        for (int compact = 0; compact < 2; ++compact)
            for (unsigned slots = 0; slots < 4; ++slots)
                for (unsigned kind = 0; kind < 5; ++kind) {
                    GuardEngine root;
                    root.plan.slots.resize(slots);
                    for (auto &s : root.plan.slots) s.kind = uint8_t(kind);
                    GuardEngine lane;
                    lane.owner = &root;
                    bool want = !batch && !compact && slots == 1 && kind == 1;
                    void *bp = batch ? (void *)&root : nullptr;
                    CHECK(guard_shared(root, bp, compact) == want);
                    CHECK(guard_shared(lane, bp, compact) == want); // lane B sees root plan
                }
    // Valid callsite pairs: stride=ceil(n*cr/128), table row0 fits kPageTableStride,
    // all reachable group logicals < stride and < 8192.
    constexpr unsigned kPageTableStride = 8192;
    for (auto [src, cr] : {std::pair<unsigned, unsigned>{HM_SOURCE_2, 2}, {HM_SOURCE_8, 2},
                           {HM_SOURCE_14, 2}, {HM_SOURCE_20, 1}}) {
        unsigned ratio = src == HM_SOURCE_20 ? 1 : 2;
        unsigned rpp = HM_PAGE_TOKENS / ratio;
        unsigned maxn = HM_CONTEXT_MAX / ratio; // groups for cr matching ratio
        if (cr == 2) maxn = HM_CONTEXT_MAX / 2;
        for (unsigned n = 1; n <= maxn; n = n < 64 ? n + 1 : n * 2) {
            for (unsigned k = 0; k < 2; ++k) {
                unsigned nn = k && n > 1 ? n - 1 : n;
                if (nn > maxn) continue;
                unsigned stride = istride(nn, cr);
                CHECK(stride >= 1 && stride <= kPageTableStride);
                CHECK((nn - 1) / rpp < stride);
                CHECK((nn - 1) / rpp < kPageTableStride);
            }
            if (n > maxn / 2) break;
        }
        unsigned stride = istride(maxn, cr);
        CHECK(stride <= kPageTableStride && (maxn - 1) / rpp < stride);
    }
    std::printf("PASS guard truth table (batch/compact/slots/kind, root+laneB) and stride bounds\n");
}

int main() {
    test_dispatch_validation();
    test_overlap_boundaries();
    test_locate_equivalence();
    test_score_bit_exact();
    test_guard_and_stride();
    if (failures) {
        std::printf("FAILURES=%u\n", failures);
        return 1;
    }
    std::printf("ALL PASS (fresh source-bound A85 review)\n");
    return 0;
}
