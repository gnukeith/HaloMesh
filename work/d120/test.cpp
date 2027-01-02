#include "shim.hpp"
#include <fstream>
#include <unordered_map>
#include <algorithm>
#include <iterator>
#include <numeric>
#include <random>
#include <sstream>

namespace {
using namespace hm;
using std::max;
using std::min;
using std::isfinite;
#ifndef PROD_INC
#define PROD_INC "prod.inc"
#endif
#include PROD_INC

static std::mt19937 rng(1151);
static void fail(const std::string &s) {
    std::fprintf(stderr, "FAIL: %s\n", s.c_str());
    std::exit(1);
}
#define CHECK(x) do { if (!(x)) fail(#x " @ line " + std::to_string(__LINE__)); } while (0)

struct Routes { std::vector<unsigned> offsets, jobs; };
static Routes build_routes(const std::vector<unsigned> &ids, unsigned E) {
    unsigned m = ids.size() / 6;
    Routes r; r.offsets.assign(E + 1, 0); r.jobs.resize(6 * m);
    for (unsigned id : ids) r.offsets[id + 1]++;
    std::partial_sum(r.offsets.begin(), r.offsets.end(), r.offsets.begin());
    auto cur = r.offsets;
    for (unsigned j = 6 * m; j-- > 0;) r.jobs[cur[ids[j]]++] = j; // stable per job
    // validate every row has 6 distinct experts and cover all slots
    std::vector<unsigned char> seen(6 * m, 0);
    for (unsigned e = 0; e < E; ++e) {
        CHECK(r.offsets[e] <= r.offsets[e + 1]);
        CHECK(valid_span(e, r.offsets[e], r.offsets[e + 1], m, E));
        for (unsigned p = r.offsets[e]; p < r.offsets[e + 1]; ++p) {
            unsigned j = r.jobs[p];
            CHECK(j < 6 * m && !seen[j]++);
            CHECK(ids[j] == e);
        }
    }
    for (unsigned ch : seen) CHECK(ch == 1);
    for (unsigned row = 0; row < m; ++row) {
        auto *q = ids.data() + 6 * row;
        CHECK(expert_order(q, E, 6) != UINT32_MAX);
    }
    return r;
}

static std::vector<unsigned> make_ids(unsigned m, unsigned E, int mode) {
    std::vector<unsigned> ids(6 * m, UINT32_MAX);
    if (mode == 0) { // uniform cycle
        for (unsigned r = 0; r < m; ++r)
            for (unsigned j = 0; j < 6; ++j) ids[6 * r + j] = (6 * r + j) % E;
    } else if (mode == 1) { // skew hot experts 0..3 + spread
        for (unsigned r = 0; r < m; ++r) {
            std::vector<unsigned> row;
            auto add = [&](unsigned e) {
                if (std::find(row.begin(), row.end(), e) == row.end()) row.push_back(e);
            };
            add(0);
            if (r < (3 * m) / 4) add(1);
            if (r < m / 2) add(2);
            if (r < m / 4) add(3);
            if (r % 3 == 0) add(4 % E);
            for (unsigned k = 0; row.size() < 6 && k < 1000; ++k) {
                unsigned cand = (r * 6 + k * 7 + 5) % E;
                add(cand);
            }
            CHECK(row.size() == 6);
            for (unsigned j = 0; j < 6; ++j) ids[6 * r + j] = row[j];
        }
    } else { // v9 tail counts over E=16, m=81
        static constexpr unsigned counts[] = {65, 1, 15, 16, 17, 31, 32,
                                              33, 47, 48, 49, 63, 64, 0, 5};
        unsigned job = 0;
        for (unsigned i = 0; i < std::size(counts); ++i)
            for (unsigned k = 0; k < counts[i]; ++k, ++job)
                ids[(job % m) * 6 + job / m] = E - 1 - i;
        for (unsigned x : ids) CHECK(x != UINT32_MAX);
    }
    return ids;
}

struct Case { std::string name; unsigned m, k, h, E; int mode; };

struct Buf {
    std::vector<uint8_t> b;
    Buf() = default;
    explicit Buf(size_t n) : b(n) {}
    uint8_t *data() { return b.data(); }
    const uint8_t *data() const { return b.data(); }
    size_t size() const { return b.size(); }
};

struct Weights {
    struct Mat { Buf data, scales; };
    std::vector<Mat> mats; // (E+1)*3
    std::vector<hm_expert> experts;
};

static Weights make_weights(unsigned E, unsigned k, unsigned h) {
    Weights W;
    W.mats.resize((E + 1) * 3);
    W.experts.resize(E + 1);
    auto fill_bytes = [&](Buf &b, unsigned seed) {
        uint32_t x = 0x9e3779b9u ^ (seed * 2654435761u);
        for (size_t i = 0; i < b.size(); ++i) {
            x = x * 1664525u + 1013904223u;
            b.b[i] = uint8_t(0x01 + ((x >> 16) % 47)); // never 0x7f for fp8 check
        }
    };
    for (unsigned e = 0; e <= E; ++e) {
        bool shared = (e == E);
        for (unsigned mt = 0; mt < 3; ++mt) {
            auto &M = W.mats[e * 3 + mt];
            bool down = (mt == 2);
            unsigned n = down ? k : h;
            unsigned blocks = (down ? h : k) / 32;
            if (!shared) {
                M.data = Buf(size_t(n) * blocks * 16);
                M.scales = Buf(size_t(n) * blocks);
                fill_bytes(M.data, e * 17 + mt * 5 + 1);
                unsigned off = 0;
                for (size_t i = 0; i < M.scales.size(); ++i)
                    M.scales.b[i] = uint8_t(120 + ((e * 3 + mt * 5 + i * 7 + off) % 15));
            } else {
                M.data = Buf(size_t(n) * blocks * 32);
                M.scales = Buf(size_t((n + 31) / 32) * blocks);
                fill_bytes(M.data, e * 17 + mt * 5 + 3);
                for (size_t i = 0; i < M.scales.size(); ++i)
                    M.scales.b[i] = uint8_t(121 + ((e * 3 + mt * 5 + i * 7) % 13));
            }
        }
        auto &m = W.experts[e];
        m.w1 = {W.mats[e * 3 + 0].data.data(), W.mats[e * 3 + 0].scales.data()};
        m.w3 = {W.mats[e * 3 + 1].data.data(), W.mats[e * 3 + 1].scales.data()};
        m.w2 = {W.mats[e * 3 + 2].data.data(), W.mats[e * 3 + 2].scales.data()};
    }
    return W;
}

static void fill_scratch(const hm_moe_grouped &p, Buf &scratch, unsigned seed) {
    GroupedScratch s(p);
    size_t end = size_t(reinterpret_cast<uint8_t *>(s.tiles + tile_capacity(p.m, p.experts)) -
                        reinterpret_cast<uint8_t *>(p.scratch));
    if (end != scratch.size())
        fail("scratch size/layout mismatch used=" + std::to_string(end) +
             " bytes=" + std::to_string(scratch.size()));
    // input x region: first m*k bf16; rest of s.out is other slots (quant untouched)
    for (size_t i = 0; i < size_t(p.m) * p.k; ++i) {
        int v = int((i * 13 + seed * 7 + 11) % 33) - 16;
        s.out[i] = bf16(float(v) * 0.25f);
    }
    for (size_t i = size_t(p.m) * p.k; i < size_t(6) * p.m * p.k; ++i) s.out[i] = 0x5a5a;
    float *sc = reinterpret_cast<float *>(s.out + size_t(p.m) * p.k);
    size_t nsc = size_t(p.m) * p.k / 32;
    for (size_t i = 0; i < 2 * nsc; ++i) sc[i] = std::ldexp(1.f, -int((i * 3 + seed) % 4));
    for (size_t i = 0; i < size_t(7) * p.m * p.hidden; ++i) s.mid[i] = 0x5a5a;
    for (size_t i = 0; i < size_t(7) * p.m * (p.hidden / 32); ++i) s.mid_scale[i] = -12345.f;
}

struct KStats {
    unsigned long barriers = 0, fetches = 0, hazards = 0;
    unsigned cols = 0;
    std::vector<uint32_t> store, mid, scale;
};

static void reset_hooks(KStats &st, unsigned m, unsigned k, unsigned h) {
    st.store.assign(size_t(6) * m * k, 0);
    st.mid.assign(size_t(7) * m * h, 0);
    st.scale.assign(size_t(7) * m * h / 32, 0);
    g_store_counts = &st.store;
    g_mid_counts = &st.mid;
    g_scale_counts = &st.scale;
    g_fetches = 0;
    g_hazards = 0;
    g_barriers.store(0);
}
static void take_stats(KStats &st) {
    st.barriers = g_barriers.load();
    st.fetches = g_fetches;
    st.hazards = g_hazards;
    g_store_counts = g_mid_counts = g_scale_counts = nullptr;
}

template <bool First, bool Shared, unsigned Rows, bench::Panel Layout, unsigned Chain>
static KStats launch_kernel(const hm_moe_grouped &p, unsigned gx, unsigned gy, unsigned &err) {
    constexpr unsigned threads = grouped_threads<Rows, Layout>;
    KStats st;
    st.cols = gx;
    reset_hooks(st, p.m, p.k, p.hidden);
    if (gx && gy) {
        run_grid(threads, gx, gy, [&] {
            if constexpr (Shared)
                grouped_project<First, true, Rows, Layout, Chain>(
                    static_cast<hm_moe_grouped>(p), &err);
            else
                grouped_project<First, false, Rows, Layout, Chain>(p, &err);
        });
    }
    take_stats(st);
    return st;
}

template <unsigned Chain>
static unsigned run_schedule(const hm_moe_grouped &p, unsigned &err) {
    err = 0;
    run_grid(512, 1, 1, [&] { grouped_schedule<Chain>(p, &err); });
    return err;
}

static std::vector<ExpertTile> expected_tiles(const hm_moe_grouped &p, unsigned rows,
                                              unsigned Chain = 2) {
    std::vector<ExpertTile> out;
    unsigned at = 0;
    for (unsigned e = 0; e < p.experts; ++e) {
        unsigned begin = p.offsets[e], end = p.offsets[e + 1];
        unsigned n = (end - begin + rows - 1) / rows;
        for (unsigned off = 0; off < n; ++off) {
            auto t = expert_tile(e, begin + off * rows, end, rows);
            t.head = chain_head(at, off, Chain);
            out.push_back(t);
        }
        at += n;
    }
    return out;
}

static unsigned pair_count(const hm_moe_grouped &p, unsigned rows) {
    unsigned pairs = 0;
    for (unsigned e = 0; e < p.experts; ++e) {
        unsigned begin = p.offsets[e], end = p.offsets[e + 1];
        unsigned n = (end - begin + rows - 1) / rows;
        pairs += n / 2;
    }
    return pairs;
}

struct Pass {
    unsigned err = 0;
    std::vector<uint8_t> ybuf;
    Buf scratch;
    unsigned rows = 0;
    KStats f1, f2, d1, d2;
    std::vector<ExpertTile> tiles;
};

template <class F>
static void with_rows_dispatch(unsigned rows, F f) {
    if (rows == 16) f.template operator()<16>();
    else if (rows == 32) f.template operator()<32>();
    else if (rows == 64) f.template operator()<64>();
    else fail("bad rows");
}

// actual padded pass with separate y buffer
template <unsigned Chain>
static Pass run_padded_full(const hm_moe_grouped &pin, const Weights &W, unsigned seed) {
    hm_moe_grouped p = pin;
    Pass out;
    out.scratch = Buf(hm_moe_grouped_scratch_bytes(p.m, p.k, p.hidden, p.experts));
    out.ybuf.assign(size_t(p.m) * p.k * sizeof(float), 0);
    p.scratch = out.scratch.data();
    p.scratch_bytes = out.scratch.size();
    p.y = reinterpret_cast<float *>(out.ybuf.data());
    fill_scratch(p, out.scratch, seed);
    out.err = run_schedule<Chain>(p, out.err);
    if (out.err) return out;
    GroupedScratch s(p);
    unsigned count = *s.count;
    out.tiles.assign(s.tiles, s.tiles + count);
    unsigned rows = expert_rows(p.m, p.experts);
    out.rows = rows;
    with_rows_dispatch(rows, [&]<unsigned Rows>() {
        constexpr bench::Panel L = bench::Panel::padded;
        constexpr unsigned cs = Chain;
        constexpr unsigned bn1 = grouped_bn<true, false, Rows, L>;
        out.f1 = launch_kernel<true, false, Rows, L, cs>(
            p, (p.hidden + bn1 - 1) / bn1, tile_limit(p.m, p.experts), out.err);
        {
            constexpr unsigned R64 = 64, bn = grouped_bn<true, true, R64, L>;
            unsigned tiles = (p.m + R64 - 1) / R64;
            out.f2 = launch_kernel<true, true, R64, L, cs>(
                p, (p.hidden + bn - 1) / bn, (tiles + cs - 1) / cs, out.err);
        }
        constexpr unsigned bn2 = grouped_bn<false, false, Rows, L>;
        out.d1 = launch_kernel<false, false, Rows, L, cs>(
            p, (p.k + bn2 - 1) / bn2, tile_limit(p.m, p.experts), out.err);
        {
            constexpr unsigned R64 = 64, bn = grouped_bn<false, true, R64, L>;
            unsigned tiles = (p.m + R64 - 1) / R64;
            out.d2 = launch_kernel<false, true, R64, L, cs>(
                p, (p.k + bn - 1) / bn, (tiles + cs - 1) / cs, out.err);
        }
    });
    return out;
}

static void check_counts(const KStats &st, unsigned m, unsigned k, unsigned h, bool First,
                         bool Shared, const std::string &tag) {
    if (st.hazards) fail(tag + " LDS shadow hazard=" + std::to_string(st.hazards));
    if (First) {
        for (size_t i = 0; i < st.mid.size(); ++i) {
            uint32_t want = ((i < size_t(6) * m * h) != Shared) ? 1u : 0u;
            if (st.mid[i] != want)
                fail(tag + " mid write count idx=" + std::to_string(i) + " got=" +
                     std::to_string(st.mid[i]) + " want=" + std::to_string(want));
        }
        for (size_t i = 0; i < st.scale.size(); ++i) {
            uint32_t want = ((i < size_t(6) * m * h / 32) != Shared) ? 1u : 0u;
            if (st.scale[i] != want)
                fail(tag + " scale write count idx=" + std::to_string(i) + " got=" +
                     std::to_string(st.scale[i]) + " want=" + std::to_string(want));
        }
    } else {
        for (size_t i = 0; i < st.store.size(); ++i) {
            uint32_t want = Shared ? (i < size_t(m) * k ? 1u : 0u) : 1u;
            if (st.store[i] != want)
                fail(tag + " store count idx=" + std::to_string(i) + " got=" +
                     std::to_string(st.store[i]) + " want=" + std::to_string(want));
        }
    }
}

static Pass run_compact_full(const hm_moe_grouped &pin, unsigned seed) {
    hm_moe_grouped p = pin;
    Pass out;
    out.scratch = Buf(hm_moe_grouped_scratch_bytes(p.m, p.k, p.hidden, p.experts));
    out.ybuf.assign(size_t(p.m) * p.k * sizeof(float), 0);
    p.scratch = out.scratch.data();
    p.scratch_bytes = out.scratch.size();
    p.y = reinterpret_cast<float *>(out.ybuf.data());
    fill_scratch(p, out.scratch, seed);
    out.err = run_schedule<1>(p, out.err);
    if (out.err) return out;
    GroupedScratch s(p);
    out.tiles.assign(s.tiles, s.tiles + *s.count);
    unsigned rows = expert_rows(p.m, p.experts);
    out.rows = rows;
    with_rows_dispatch(rows, [&]<unsigned Rows>() {
        constexpr bench::Panel L = bench::Panel::compact_bk128;
        constexpr unsigned cs = 1;
        {
            constexpr unsigned bn = grouped_bn<true, false, Rows, L>;
            unsigned cols = (p.hidden + bn - 1) / bn;
            constexpr unsigned per = Rows == 64 ? 5 : 6;
            unsigned blocks = grouped_blocks(p.m, Rows, cols, 20 * per);
            out.f1 = launch_kernel<true, false, Rows, L, cs>(p, blocks, 1, out.err);
        }
        {
            constexpr unsigned R64 = 64, bn = grouped_bn<true, true, R64, L>;
            unsigned cols = (p.hidden + bn - 1) / bn;
            unsigned tiles = (p.m + R64 - 1) / R64;
            out.f2 = launch_kernel<true, true, R64, L, cs>(p, cols, tiles, out.err);
        }
        {
            constexpr unsigned bn = grouped_bn<false, false, Rows, L>;
            unsigned cols = (p.k + bn - 1) / bn;
            constexpr unsigned per = Rows == 64 ? 5 : 10;
            unsigned blocks = grouped_blocks(p.m, Rows, cols, 20 * per);
            out.d1 = launch_kernel<false, false, Rows, L, cs>(p, blocks, 1, out.err);
        }
        {
            constexpr unsigned R64 = 64, bn = grouped_bn<false, true, R64, L>;
            unsigned cols = (p.k + bn - 1) / bn;
            unsigned tiles = (p.m + R64 - 1) / R64;
            out.d2 = launch_kernel<false, true, R64, L, cs>(p, cols, tiles, out.err);
        }
    });
    return out;
}

static size_t active_prefix(const hm_moe_grouped &p) {
    return size_t(6) * p.m * p.k * 2 + size_t(7) * p.m * p.hidden * 2 +
           size_t(7) * p.m * (p.hidden / 32) * 4;
}

static void compare_bytes(const void *a, const void *b, size_t n, const std::string &tag) {
    if (std::memcmp(a, b, n) != 0) {
        const uint8_t *x = static_cast<const uint8_t *>(a), *y = static_cast<const uint8_t *>(b);
        size_t i = 0;
        while (i < n && x[i] == y[i]) ++i;
        fail(tag + " first byte diff @" + std::to_string(i) + " got=" + std::to_string(x[i]) +
             " want=" + std::to_string(y[i]));
    }
}

static uint64_t fnv64(const void *p, size_t n) {
    const uint8_t *b = static_cast<const uint8_t *>(p);
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}
static std::unordered_map<std::string, uint64_t> g_golden;
static std::ofstream g_golden_out;
static void golden_check(const std::string &key, const void *p, size_t n) {
    uint64_t h = fnv64(p, n);
    auto it = g_golden.find(key);
    if (it != g_golden.end() && it->second != h)
        fail("golden mismatch " + key + " got=" + std::to_string(h) +
             " want=" + std::to_string(it->second));
    if (g_golden_out.is_open()) g_golden_out << key << " " << h << "\n";
}

static void check_pass_pair(const hm_moe_grouped &p, const Pass &ref, const Pass &ch,
                            const std::string &tag, bool verbose) {
    CHECK(ref.err == 0 && ch.err == 0);
    // schedule descriptors
    auto exp = expected_tiles(p, ch.rows, 2);
    if (ch.tiles.size() != exp.size())
        fail(tag + " tile count got=" + std::to_string(ch.tiles.size()) + " want=" +
             std::to_string(exp.size()));
    if (ch.tiles.size() > tile_capacity(p.m, p.experts)) fail(tag + " tile capacity");
    unsigned heads = 0, pairs_r = pair_count(p, ch.rows);
    for (size_t i = 0; i < exp.size(); ++i) {
        auto &g = ch.tiles[i]; auto &w = exp[i];
        if (g.id != w.id || g.begin != w.begin || g.rows != w.rows || g.head != w.head)
            fail(tag + " tile descriptor mismatch idx=" + std::to_string(i) + " head=" +
                 std::to_string(g.head) + " wanthead=" + std::to_string(w.head));
        if (g.head == i) ++heads;
    }
    if (heads != (unsigned)exp.size() - pairs_r)
        fail(tag + " head count mismatch");
    if (ch.tiles.size() != ref.tiles.size()) fail(tag + " ref tiles size");
    for (size_t i = 0; i < exp.size(); ++i)
        if (ref.tiles[i].id != exp[i].id || ref.tiles[i].begin != exp[i].begin ||
            ref.tiles[i].rows != exp[i].rows || ref.tiles[i].head != i)
            fail(tag + " ref schedule mismatch");

    // per-kernel counts/hazards/barriers/fetch
    const KStats *rks[] = {&ref.f1, &ref.f2, &ref.d1, &ref.d2};
    const KStats *cks[] = {&ch.f1, &ch.f2, &ch.d1, &ch.d2};
    const char *names[] = {"f1", "f2", "d1", "d2"};
    const bool firsts[] = {true, true, false, false};
    const bool shareds[] = {false, true, false, true};
    unsigned shared_tiles = (p.m + 63) / 64;
    unsigned shared_pairs = shared_tiles / 2;
    bool split_first = firsts[0] && ch.rows <= 32;
    unsigned long fetch_ref_tot = 0, fetch_ch_tot = 0;
    for (int q = 0; q < 4; ++q) {
        check_counts(*cks[q], p.m, p.k, p.hidden, firsts[q], shareds[q],
                     tag + " " + names[q]);
        if (rks[q]->hazards) fail(tag + " ref hazard " + names[q]);
        unsigned pairs = shareds[q] ? shared_pairs : pairs_r;
        unsigned extra = pairs * cks[q]->cols * (1 + ((q == 0 && split_first) ? 1 : 0));
        if (cks[q]->barriers != rks[q]->barriers + extra)
            fail(tag + " " + names[q] + " barriers got=" + std::to_string(cks[q]->barriers) +
                 " want=" + std::to_string(rks[q]->barriers + extra) + " ref=" +
                 std::to_string(rks[q]->barriers) + " (pairs=" + std::to_string(pairs) + ")");
        if (pairs == 0) {
            if (cks[q]->fetches != rks[q]->fetches)
                fail(tag + " " + names[q] + " fetch changed with no pairs");
        } else if (!(cks[q]->fetches < rks[q]->fetches)) {
            fail(tag + " " + names[q] + " fetch did not drop got=" +
                 std::to_string(cks[q]->fetches) + " ref=" + std::to_string(rks[q]->fetches));
        }
        fetch_ref_tot += rks[q]->fetches;
        fetch_ch_tot += cks[q]->fetches;
    }
    // bit parity: y + computed scratch regions (tiles heads intentionally differ)
    compare_bytes(ref.ybuf.data(), ch.ybuf.data(), ref.ybuf.size(), tag + " y");
    compare_bytes(ref.scratch.b.data(), ch.scratch.b.data(), active_prefix(p), tag + " scratch");
    golden_check(tag + "|y", ref.ybuf.data(), ref.ybuf.size());
    golden_check(tag + "|scratch", ref.scratch.b.data(), active_prefix(p));
    if (verbose) {
        std::printf("  %-28s rows=%2u tiles=%3zu heads=%3u pairs=%2u fetch %llu->%llu "
                    "barriers f1:%lu/%lu d1:%lu/%lu ok\n",
                    tag.c_str(), ch.rows, ch.tiles.size(), heads, pairs_r,
                    (unsigned long long)fetch_ref_tot, (unsigned long long)fetch_ch_tot,
                    ref.f1.barriers, ch.f1.barriers, ref.d1.barriers, ch.d1.barriers);
    }
}

static void run_case(const Case &c, bool verbose) {
    auto ids = make_ids(c.m, c.E, c.mode);
    auto rt = build_routes(ids, c.E);
    auto W = make_weights(c.E, c.k, c.h);
    std::vector<float> routes(6 * c.m);
    for (unsigned j = 0; j < 6 * c.m; ++j)
        routes[j] = 0.25f + 0.03125f * float((j * 7 + 3) % 9);
    hm_moe_grouped p{};
    p.expert = W.experts.data();
    p.offsets = rt.offsets.data();
    p.jobs = rt.jobs.data();
    p.routes = routes.data();
    p.m = c.m; p.k = c.k; p.hidden = c.h; p.experts = c.E;
    auto ref = run_padded_full<1>(p, W, 7);
    auto ch = run_padded_full<2>(p, W, 7);
    check_pass_pair(p, ref, ch, c.name, verbose);
    // compact control on selected shapes
    if (c.mode == 1 && c.m == 65 && c.E == 48) {
        auto cp = run_compact_full(p, 7);
        CHECK(cp.err == 0);
        check_counts(cp.f1, p.m, p.k, p.hidden, true, false, c.name + " compact f1");
        check_counts(cp.f2, p.m, p.k, p.hidden, true, true, c.name + " compact f2");
        check_counts(cp.d1, p.m, p.k, p.hidden, false, false, c.name + " compact d1");
        check_counts(cp.d2, p.m, p.k, p.hidden, false, true, c.name + " compact d2");
        CHECK(cp.f1.hazards + cp.f2.hazards + cp.d1.hazards + cp.d2.hazards == 0);
        compare_bytes(ref.ybuf.data(), cp.ybuf.data(), ref.ybuf.size(), c.name + " compact y");
        compare_bytes(ref.scratch.b.data(), cp.scratch.b.data(), active_prefix(p),
                      c.name + " compact scratch");
        if (verbose) std::printf("  %-28s compact_bk128 bit-equal, no hazard\n", c.name.c_str());
    }
}

static void error_checks() {
    // invalid CSR: duplicate job slot in expert 0 span -> expert_order fails; count 0 both chains.
    Case c{"err-csr", 33, 64, 64, 13, 1};
    auto ids = make_ids(c.m, c.E, c.mode);
    auto rt = build_routes(ids, c.E);
    auto W = make_weights(c.E, c.k, c.h);
    std::vector<float> routes(6 * c.m, 0.25f);
    auto jobs = rt.jobs;
    // duplicate first job of expert 0 into next slot if span >1
    CHECK(rt.offsets[1] - rt.offsets[0] >= 2);
    jobs[rt.offsets[0] + 1] = jobs[rt.offsets[0]];
    Buf scratch(hm_moe_grouped_scratch_bytes(c.m, c.k, c.h, c.E));
    hm_moe_grouped p{};
    p.expert = W.experts.data(); p.offsets = rt.offsets.data(); p.jobs = jobs.data();
    p.routes = routes.data(); p.scratch = scratch.data(); p.scratch_bytes = scratch.size();
    p.m = c.m; p.k = c.k; p.hidden = c.h; p.experts = c.E;
    for (unsigned ch : {1u, 2u}) {
        unsigned err = 0;
        if (ch == 1) err = run_schedule<1>(p, err); else err = run_schedule<2>(p, err);
        if (err != HM_INVALID_ARGUMENT) fail("invalid CSR not rejected chain=" + std::to_string(ch));
        GroupedScratch s(p);
        if (*s.count != 0) fail("invalid CSR count nonzero");
    }
    // invalid weight code 255 on hot routed expert0 w1: same HM_NONFINITE; no hazard.
    c = {"err-weight", 65, 192, 192, 25, 1};
    ids = make_ids(c.m, c.E, c.mode);
    rt = build_routes(ids, c.E);
    W = make_weights(c.E, c.k, c.h);
    routes.assign(6 * c.m, 0.25f);
    // poison one scale byte in expert0 w1 block 0 row 0 -> code 255
    W.mats[0].scales.b[0] = 255;
    Buf sc1(hm_moe_grouped_scratch_bytes(c.m, c.k, c.h, c.E));
    Buf sc2(hm_moe_grouped_scratch_bytes(c.m, c.k, c.h, c.E));
    std::vector<uint8_t> y(4 * size_t(c.m) * c.k, 0);
    hm_moe_grouped base{};
    base.expert = W.experts.data(); base.offsets = rt.offsets.data(); base.jobs = rt.jobs.data();
    base.routes = routes.data(); base.scratch_bytes = sc1.size();
    base.m = c.m; base.k = c.k; base.hidden = c.h; base.experts = c.E;
    unsigned err_ref = 0, err_ch = 0;
    for (int which = 0; which < 2; ++which) {
        hm_moe_grouped p = base;
        p.scratch = which ? sc2.data() : sc1.data();
        p.y = reinterpret_cast<float *>(y.data() + (which ? y.size() / 2 : 0));
        unsigned &e = which ? err_ch : err_ref;
        run_schedule<2>(p, e);
        CHECK(e == 0);
        KStats st = launch_kernel<true, false, 16, bench::Panel::padded, 2>(
            p, (p.hidden + 63) / 64, tile_limit(p.m, p.experts), e);
        if (e != HM_NONFINITE) fail("invalid weight code not HM_NONFINITE got=" + std::to_string(e));
        if (st.hazards) fail("invalid weight hazard");
    }
    if (err_ref != err_ch) fail("error code mismatch");
}

} // namespace

int main(int argc, char **argv) {
    mallopt(M_ARENA_MAX, 2);
    hm::sh_map.reserve(1u << 17);
    bool verbose = true;
    std::vector<std::string> filters;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-q") { verbose = false; continue; }
        if (a == "--") continue;
        filters.push_back(a);
    }
    if (const char *g = std::getenv("HM_GOLDEN")) {
        std::ifstream in(g);
        std::string key; uint64_t h;
        while (in >> key >> h) g_golden[key] = h;
    }
    if (const char *o = std::getenv("HM_GOLDEN_OUT")) g_golden_out.open(o);
    init_wave_bars();
    std::vector<Case> cases{
        {"m15-E6-rows16-uniform", 15, 192, 192, 6, 0},
        {"m17-E13-rows16-skew", 17, 192, 192, 13, 1},
        {"m33-E13-rows16-skew", 33, 192, 192, 13, 1},
        {"m35-E13-rows32-skew", 35, 192, 192, 13, 1},
        {"m65-E25-rows16-skew", 65, 192, 192, 25, 1},
        {"m65-E48-rows16-skew", 65, 224, 96, 48, 1},
        {"m81-E16-rows32-tails", 81, 192, 192, 16, 2},
        {"m128-E48-rows16-uniform", 128, 192, 192, 48, 0},
        {"m129-E25-rows32-skew", 129, 192, 192, 25, 1},
        {"m257-E25-rows64-skew", 257, 192, 192, 25, 1},
        {"m513-E48-rows64-skew", 513, 192, 192, 48, 1},
        {"m33-E13-k64-h64", 33, 64, 64, 13, 1},
    };
    size_t ran = 0;
    try {
    for (auto &c : cases) {
        bool pick = filters.empty();
        for (auto &f : filters) if (c.name.find(f) != std::string::npos) pick = true;
        if (!pick) continue;
        if (std::getenv("HM_TRACE")) std::fprintf(stderr, "CASE %s\n", c.name.c_str());
        run_case(c, verbose);
        ++ran;
    }
    if (!ran) fail("no cases selected");
    error_checks();
    } catch (const std::exception &e) {
        std::fprintf(stderr, "EXCEPTION: %s\n", e.what());
        return 1;
    }
    if (g_golden_out.is_open()) g_golden_out.flush();
    std::printf("ALL PASS cases=%zu (chained bit-equal, coverage + barrier + fetch/hazard)\n", ran);
    return 0;
}
