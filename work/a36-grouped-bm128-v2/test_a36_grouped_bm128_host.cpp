// Host verification for the opt-in A36 grouped MoE BM=128 tile-reuse path.
// Compile with -ffp-contract=off -fno-fast-math and the pinned kernel headers.
#include "grouped.hpp"
#include "packed.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

using std::array;
using std::vector;
using u64 = uint64_t;

static void require(bool ok, const char *why) {
    if (!ok) throw std::runtime_error(why);
}

static unsigned mix(unsigned x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    return x * 0x846ca68bu;
}

static constexpr unsigned Experts = 384;
static constexpr unsigned TopK = 6;
static constexpr unsigned A36Arena = 26112;

// ---------------------------------------------------------------------------
// Deterministic routes and CSR (uniform and three-hot-expert skew).

struct Routes {
    unsigned m;
    vector<unsigned> ids, counts, offsets, jobs, order;
    vector<float> routes;

    Routes(unsigned rows, bool skew)
        : m(rows), ids(6 * rows), counts(Experts, 0), offsets(Experts + 1, 0),
          jobs(6 * rows), order(rows), routes(6 * rows) {
        std::mt19937 rng(0xa36u + rows * 131u + (skew ? 1u : 0u));
        for (unsigned r = 0; r < rows; ++r) {
            unsigned chosen[TopK];
            unsigned n = 0;
            if (skew) {
                chosen[n++] = 0;
                chosen[n++] = 1;
                chosen[n++] = 2;
            }
            while (n < TopK) {
                unsigned e = rng() % Experts;
                bool seen = false;
                for (unsigned j = 0; j < n; ++j)
                    seen = seen || chosen[j] == e;
                if (!seen) chosen[n++] = e;
            }
            for (unsigned j = 0; j < TopK; ++j) ids[r * TopK + j] = chosen[j];
        }
        for (unsigned id : ids) ++counts[id];
        for (unsigned e = 0; e < Experts; ++e) offsets[e + 1] = offsets[e] + counts[e];
        require(offsets.back() == 6 * m, "CSR total");
        vector<vector<unsigned>> buckets(Experts);
        for (unsigned r = 0; r < m; ++r)
            for (unsigned j = 0; j < TopK; ++j)
                buckets[ids[r * TopK + j]].push_back(r * TopK + j);
        unsigned at = 0;
        for (unsigned e = 0; e < Experts; ++e)
            for (auto it = buckets[e].rbegin(); it != buckets[e].rend(); ++it)
                jobs[at++] = *it;
        require(at == 6 * m, "job permutation");
        for (unsigned job = 0; job < 6 * m; ++job)
            routes[job] = std::ldexp(float(1 + mix(job * 7 + 3) % 63),
                                     int(job % 3) ? -7 : -25);
        for (unsigned r = 0; r < m; ++r) {
            order[r] = hm::expert_order(ids.data() + r * TopK, Experts);
            require(order[r] != UINT32_MAX, "route order");
        }
        for (unsigned e = 0; e < Experts; ++e)
            require(hm::valid_span(e, offsets[e], offsets[e + 1], m, Experts), "CSR span");
    }
};

// ---------------------------------------------------------------------------
// Production descriptor helpers and A36 shape geometry.

struct Plan {
    vector<hm::ExpertTile> tiles;
    vector<unsigned> ends;
};

static Plan build_plan(const vector<unsigned> &offsets, unsigned experts,
                       unsigned first_id = 0) {
    Plan p;
    unsigned units = 0;
    for (unsigned e = 0; e < experts; ++e) {
        unsigned begin = offsets[e], end = offsets[e + 1];
        unsigned jobs = end - begin;
        unsigned expected = hm::grouped_bm128_descriptors(jobs);
        unsigned old = unsigned(p.tiles.size());
        p.tiles.resize(old + expected);
        p.ends.resize(old + expected);
        if (!expected) {
            require(hm::grouped_bm128_expert_units(jobs) == 0, "empty expert units");
            continue;
        }
        vector<hm::ExpertTile> tiles(expected);
        vector<unsigned> ends(expected);
        unsigned made = hm::grouped_bm128_expert_tiles(first_id + e, begin, end, tiles.data());
        require(made == expected, "descriptor count");
        unsigned before = units;
        unsigned made_ends =
            hm::grouped_bm128_expert_ends(first_id + e, begin, end, units, ends.data());
        require(made_ends == expected, "descriptor ends");
        require(ends.back() - before == hm::grouped_bm128_expert_units(jobs), "expert units");
        units = ends.back();
        for (unsigned i = 0; i < expected; ++i) {
            require(tiles[i].id == first_id + e, "descriptor expert");
            require(tiles[i].rows >= 1 && tiles[i].rows <= 128, "descriptor rows");
            require(tiles[i].begin >= begin && tiles[i].begin + tiles[i].rows <= end,
                    "descriptor span");
            if (i) {
                require(tiles[i].begin == tiles[i - 1].begin + tiles[i - 1].rows,
                        "descriptor sequence");
                require(ends[i] > ends[i - 1], "unit ends increasing");
            }
            p.tiles[old + i] = tiles[i];
            p.ends[old + i] = ends[i];
        }
        require(tiles.front().begin == begin, "first descriptor start");
        require(tiles.back().begin + tiles.back().rows == end, "last descriptor end");
    }
    return p;
}

static void check_plan(const Routes &r, const Plan &p) {
    unsigned limit = hm::tile_limit(r.m, Experts);
    unsigned capacity = hm::tile_capacity(r.m, Experts);
    require(p.tiles.size() <= limit, "descriptor exceeds tile_limit");
    require(p.tiles.size() <= capacity, "descriptor exceeds tile_capacity");
    require(p.tiles.size() <= 6 * r.m, "descriptor exceeds 6M");
    require(p.ends.size() == p.tiles.size(), "ends size");
    for (size_t i = 0; i < p.tiles.size(); ++i) {
        const auto &t = p.tiles[i];
        require(t.rows && t.rows <= 128, "BM128 cap");
        require(t.begin >= r.offsets[t.id] && t.begin + t.rows <= r.offsets[t.id + 1],
                "descriptor stays in expert");
        if (i) require(p.ends[i] > p.ends[i - 1], "ends strictly increasing");
    }
}

struct Shape {
    bool a36;
    unsigned rows, bn, depth, wave_cols, fragments, passes, across;
    bool split_first, wide_n;
};

static Shape a36_shape(unsigned tile_rows, bool first) {
    unsigned rows = hm::grouped_bm128_round_rows(tile_rows);
    unsigned proj = first ? 2u : 1u;
    unsigned wc = hm::grouped_bm128_wave_cols(rows);
    return {true, rows, hm::grouped_bm128_bn(rows),
            hm::grouped_bm128_depth(rows, proj), wc, wc / 16,
            hm::grouped_bm128_passes(rows), hm::grouped_bm128_bn(rows) / wc, false, false};
}

static Shape baseline_shape(unsigned m, bool first, bool shared) {
    unsigned rows = shared ? 64 : hm::expert_rows(m, Experts);
    bool wide = !first && rows <= 32;
    unsigned bn = wide ? 128 : 64;
    bool split = first && !shared && rows <= 32;
    unsigned columns = wide ? rows / 16 : (split ? 1 : 2);
    return {false, rows, bn, shared ? 2u : 4u, 0, columns, 1, 0, split, wide};
}

// Calls fn(wave, base, bc, fragments, active). A36 returns one callback per
// pass; baseline passes always have active=true except its short-tile guard.
template <class F> static void visit_waves(const Shape &s, F fn) {
    if (s.a36) {
        for (unsigned wave = 0; wave < 8; ++wave) {
            unsigned bc = s.wave_cols * (wave % s.across);
            for (unsigned pss = 0; pss < s.passes; ++pss) {
                unsigned base = 16 * (wave / s.across) + 64 * pss;
                fn(wave, base, bc, s.fragments, true);
            }
        }
        return;
    }
    for (unsigned wave = 0; wave < 8; ++wave) {
        bool active = !(s.split_first && s.rows == 16 && wave >= 4);
        unsigned base = s.split_first ? (s.rows == 16 ? 0 : (wave / 4) * 16)
                        : s.wide_n  ? (s.rows == 16 ? 0 : s.rows == 32 ? (wave / 4) * 16
                                                                      : (wave / 2) * 16)
                                    : (wave / 2) * 16;
        unsigned bc = s.split_first ? (s.rows == 16 ? wave * 16 : (wave % 4) * 16)
                      : s.wide_n  ? (s.rows == 16 ? wave * 16
                                     : s.rows == 32 ? (wave % 4) * 32
                                                    : (wave % 2) * 64)
                                  : (wave % 2) * 32;
        fn(wave, base, bc, s.fragments, active);
    }
}

// ---------------------------------------------------------------------------
// Geometry, LDS budget, loader and activation-strip coverage.

static void test_geometry() {
    static_assert(hm::grouped_bm128_lds_bytes(16, 2) == 19008);
    static_assert(hm::grouped_bm128_lds_bytes(16, 1) == 19584);
    static_assert(hm::grouped_bm128_lds_bytes(32, 2) == 19584);
    static_assert(hm::grouped_bm128_lds_bytes(32, 1) == 21760);
    static_assert(hm::grouped_bm128_lds_bytes(64, 2) == 26112);
    static_assert(hm::grouped_bm128_lds_bytes(64, 1) == 17408);
    static_assert(hm::grouped_bm128_lds_bytes(128, 2) == 26112);
    static_assert(hm::grouped_bm128_lds_bytes(128, 1) == 26112);
    static_assert(hm::grouped_bm128_pass_rows(128, 2) == 64);
    static_assert(hm::grouped_bm128_depth(128, 2) == 2);
    static_assert(hm::grouped_bm128_pass_rows(64, 2) == 64);

    for (unsigned live = 1; live <= 128; ++live) {
        unsigned r = hm::grouped_bm128_round_rows(live);
        require(r == 16 || r == 32 || r == 64 || r == 128, "rounded rows");
        require(r >= live && (r == 16 ? live <= 16 : r == 32 ? live <= 32
                                : r == 64             ? live <= 64
                                                      : live <= 128),
                "row bucket");
        for (unsigned proj : {1u, 2u}) {
            unsigned bn = hm::grouped_bm128_bn(r);
            unsigned depth = hm::grouped_bm128_depth(r, proj);
            unsigned pass_rows = hm::grouped_bm128_pass_rows(r, proj);
            require(depth == 1 || depth == 2, "depth");
            require(pass_rows == (r == 128 && proj == 2 ? 64u : r), "pass rows");
            require(hm::grouped_bm128_lds_bytes(r, proj) ==
                        depth * 68 * (pass_rows + proj * bn) +
                            (r == 16 && proj == 2 ? 512u : 0u),
                    "lds formula");
            require(hm::grouped_bm128_lds_bytes(r, proj) <= A36Arena, "lds bound");
            require((r == 128) == (hm::grouped_bm128_passes(r) == 2), "passes");
            if (proj == 2)
                require(pass_rows * hm::grouped_bm128_passes(r) == r,
                        "sequential row passes");
            require(hm::grouped_bm128_wave_cols(r) == (r == 16 ? 16u : 32u), "wave cols");
            require(hm::grouped_bm128_tile_units(r) == 128 / bn, "units");
        }
    }

    // Full and partial cell coverage for every A36 and baseline shape.
    for (unsigned live = 1; live <= 128; ++live) {
        for (unsigned first : {0u, 1u}) {
            Shape s = a36_shape(live, first != 0);
            for (unsigned rows_test : {s.rows, live}) {
                unsigned staged = 16 * ((rows_test + 15) / 16);
                vector<unsigned char> seen(size_t(rows_test) * s.bn, 0);
                visit_waves(s, [&](unsigned, unsigned base, unsigned bc, unsigned frags,
                                   bool active) {
                    if (!active || base >= rows_test) return;
                    require(base + 15 < staged, "active band inside staged LDS");
                    for (unsigned j = 0; j < frags; ++j)
                        for (unsigned d = 0; d < 8; ++d)
                            for (unsigned half = 0; half < 2; ++half) {
                                unsigned row = base + 2 * d + half;
                                if (row >= rows_test) continue;
                                for (unsigned lane = 0; lane < 16; ++lane) {
                                    unsigned col = bc + 16 * j + lane;
                                    require(col < s.bn, "shape column");
                                    auto &slot = seen[size_t(row) * s.bn + col];
                                    require(!slot, "duplicate shape cell");
                                    slot = 1;
                                }
                            }
                });
                for (unsigned char v : seen) require(v == 1, "missing shape cell");
            }
        }
    }

    // Loader and activation-strip coverage is independent of tile rows and
    // wave activity.
    for (unsigned R : {16u, 32u, 64u, 128u}) {
        for (unsigned first : {0u, 1u}) {
            Shape s = a36_shape(R, first != 0);
            unsigned pass_rows = hm::grouped_bm128_pass_rows(R, first ? 2u : 1u);
            require(pass_rows == (R == 128 && first ? 64u : R), "subpass rows");
            for (unsigned shared = 0; shared < 2; ++shared) {
                unsigned F = shared ? 2u : 1u;
                unsigned entries = s.bn * s.depth * F;
                unsigned loads = (entries + 255) / 256;
                require(loads >= 1 && loads <= 2, "loader loads");
                vector<unsigned char> seen(entries, 0);
                for (unsigned t = 0; t < 256; ++t)
                    for (unsigned li = 0; li < loads; ++li) {
                        unsigned i = t + 256 * li;
                        if (i >= entries) continue;
                        unsigned c = i / (s.depth * F);
                        unsigned rem = i % (s.depth * F);
                        unsigned b = rem / F, half = rem % F;
                        require(c < s.bn && b < s.depth && half < F, "loader entry");
                        require(i == (c * s.depth + b) * F + half, "loader inverse");
                        require(!seen[i], "loader duplicate");
                        seen[i] = 1;
                    }
                for (unsigned char v : seen) require(v == 1, "loader missing");
                for (unsigned b = 0; b < s.depth; ++b) {
                    vector<unsigned char> scale_seen(s.bn, 0);
                    for (unsigned c = 0; c < s.bn; ++c) {
                        unsigned at = hm::grouped_bm128_scale_row(c, b, s.depth);
                        require(at < s.bn, "scale row bounds");
                        require(!scale_seen[at], "scale row collision");
                        scale_seen[at] = 1;
                    }
                    for (unsigned char v : scale_seen) require(v == 1, "scale row missing");
                }
                for (unsigned live_rows = 1; live_rows <= pass_rows; ++live_rows) {
                    unsigned staged = 16 * ((live_rows + 15) / 16);
                    require(staged <= pass_rows, "staged > pass rows");
                    unsigned total = 4 * s.depth * staged;
                    vector<unsigned char> strips(total, 0);
                    unsigned scale_writes = 0;
                    for (unsigned t = 0; t < 256; ++t)
                        for (unsigned j = 0;; ++j) {
                            unsigned i = t + 256 * j;
                            if (i >= total) break;
                            unsigned row = i / (4 * s.depth);
                            unsigned rem = i % (4 * s.depth);
                            unsigned b = rem / 4, strip = rem % 4;
                            require(row < staged && b < s.depth && strip < 4,
                                    "activation strip");
                            require(!strips[i], "activation strip duplicate");
                            strips[i] = 1;
                            if (!strip) ++scale_writes;
                        }
                    for (unsigned char v : strips) require(v == 1, "activation strip missing");
                    require(scale_writes == s.depth * staged, "activation scale writes");
                    require(staged == 16 * ((live_rows + 15) / 16) &&
                                staged <= pass_rows && (pass_rows - staged) % 16 == 0,
                            "empty band accounting");
                }
            }
        }
    }

    // Baseline geometry also covers each output cell exactly once.
    for (unsigned m : {17u, 65u, 1025u}) {
        for (unsigned first : {0u, 1u})
            for (unsigned shared : {0u, 1u}) {
                Shape s = baseline_shape(m, first != 0, shared != 0);
                unsigned live = shared ? 40 : 33;
                if (live > s.rows) live = s.rows;
                vector<unsigned char> seen(size_t(live) * s.bn, 0);
                visit_waves(s, [&](unsigned, unsigned base, unsigned bc, unsigned frags,
                                   bool active) {
                    if (!active || base >= live) return;
                    for (unsigned j = 0; j < frags; ++j)
                        for (unsigned d = 0; d < 8; ++d)
                            for (unsigned half = 0; half < 2; ++half) {
                                unsigned row = base + 2 * d + half;
                                if (row >= live) continue;
                                for (unsigned lane = 0; lane < 16; ++lane) {
                                    unsigned col = bc + 16 * j + lane;
                                    require(col < s.bn, "baseline column");
                                    auto &slot = seen[size_t(row) * s.bn + col];
                                    require(!slot, "duplicate baseline cell");
                                    slot = 1;
                                }
                            }
                });
                for (unsigned char v : seen) require(v == 1, "missing baseline cell");
            }
    }
}

// HMU2 scale packer for synthetic matrices.
struct SmallScales {
    vector<unsigned> codes;
    vector<unsigned> pages;
    vector<hm_exceptions> exceptions;
    vector<uint8_t> values;
    uint32_t lut = 0x7b7a7978u;

    SmallScales() = default;
    explicit SmallScales(const vector<uint8_t> &raw)
        : codes((raw.size() + 15) / 16, 0), pages((raw.size() + 1023) / 1024, 0),
          exceptions(32) {
        for (unsigned i = 0; i < raw.size(); ++i) {
            unsigned code = 0;
            while (code < 4 && uint8_t(lut >> (8 * code)) != raw[i]) ++code;
            if (code < 4) {
                codes[i / 16] |= code << (2 * (i % 16));
            } else {
                unsigned &page = pages[i / 1024];
                if (!page) {
                    page = unsigned(exceptions.size());
                    exceptions.resize(page + 32);
                }
                auto &e = exceptions[page + (i / 32) % 32];
                if (!e.mask) e.base = unsigned(values.size());
                e.mask |= 1u << (i % 32);
                values.push_back(raw[i]);
            }
        }
        values.push_back(0);
    }
    hm_scales2 view() const {
        return {codes.data(), lut, pages.data(), exceptions.data(), values.data()};
    }
};

static void test_scale_and_index() {
    struct Case {
        unsigned n, blocks;
    };
    for (Case c : {Case{768, 160}, Case{5120, 24}, Case{96, 5}, Case{160, 3},
                   Case{32, 1}, Case{64, 2}}) {
        size_t fp8_scale_words = size_t((c.n + 31) / 32) * c.blocks;
        for (unsigned col = 0; col < c.n; ++col)
            for (unsigned block = 0; block < c.blocks; ++block) {
                size_t raw = hm::grouped_bm128_data_index(false, col, block, c.blocks, 0);
                require(raw == size_t(col) * c.blocks + block, "raw data index");
                require(hm::grouped_bm128_data_index(false, col, block, c.blocks, 1) == raw,
                        "raw half ignored");
                require(hm::grouped_bm128_data_index(true, col, block, c.blocks, 0) ==
                            2 * raw,
                        "fp8 low data index");
                require(hm::grouped_bm128_data_index(true, col, block, c.blocks, 1) ==
                            2 * raw + 1,
                        "fp8 high data index");
                require(hm::grouped_bm128_scale_index(false, col, block, c.blocks) == raw,
                        "mx scale index");
                size_t fs = hm::grouped_bm128_scale_index(true, col, block, c.blocks);
                require(fs == size_t(col / 32) * c.blocks + block, "fp8 scale index");
                require(fs < fp8_scale_words, "fp8 scale bounds");
                if (col) {
                    size_t prev =
                        hm::grouped_bm128_scale_index(true, col - 1, block, c.blocks);
                    require((fs == prev) == ((col / 32) == ((col - 1) / 32)), "scale block");
                }
            }
    }

    // HMU2 packed scales round-trip raw codes, including exception pages.
    for (unsigned size : {1u, 31u, 32u, 33u, 1023u, 1024u, 1025u, 1057u}) {
        vector<uint8_t> raw(size);
        for (unsigned i = 0; i < size; ++i) raw[i] = uint8_t(117 + mix(i + 17) % 10);
        SmallScales table(raw);
        hm_scales2 s = table.view();
        for (unsigned i = 0; i < size; ++i) {
            unsigned word = table.codes[i / 16];
            require(hm::unpack_scale2(s, i, word) == raw[i], "HMU2 round trip");
            require(hm::unpack_scale2(s, i, s.codes[i / 16]) == raw[i], "HMU2 word load");
        }
        for (unsigned i : {0u, 1023u, 1024u, 1025u, 1055u, 1056u}) {
            if (i < size) {
                unsigned word = table.codes[i / 16];
                require(hm::unpack_scale2(s, i, word) == raw[i], "HMU2 page boundary");
            }
        }
    }
    require(!std::isfinite(hm::scale(255)), "scale 255 must be rejected");
}

// ---------------------------------------------------------------------------
// Full-width schedule audit: every CSR row and 16-column fragment has one owner.

struct AuditStats {
    u64 tasks = 0, skipped = 0, cells = 0;
};

static AuditStats audit_tasks(const Routes &r, const Plan &plan, bool shared,
                              unsigned projections, unsigned n, unsigned blocks) {
    require(n && n % 32 == 0, "audit N alignment");
    require(blocks >= 1, "audit blocks");
    unsigned m = r.m;
    unsigned rows_total = shared ? m : 6 * m;
    vector<unsigned> owner(rows_total);
    if (shared) {
        std::fill(owner.begin(), owner.end(), Experts);
    } else {
        for (unsigned e = 0; e < Experts; ++e)
            for (unsigned pos = r.offsets[e]; pos < r.offsets[e + 1]; ++pos)
                owner[pos] = e;
    }
    unsigned chunks = n / 16;
    vector<unsigned char> seen(size_t(rows_total) * chunks, 0);
    unsigned stripes = (n + 127) / 128;
    unsigned total_units =
        shared ? hm::grouped_bm128_expert_units(r.m) : unsigned(plan.ends.back());
    u64 tasks_total = u64(total_units) * stripes;
    AuditStats st;
    unsigned workers = 80;
    for (unsigned worker = 0; worker < workers; ++worker) {
        for (u64 id = worker; id < tasks_total; id += workers) {
            unsigned unit = unsigned(id / stripes);
            hm::ExpertTile tile;
            unsigned first;
            if (shared) {
                unsigned i = unit / 2;
                first = 2 * i;
                unsigned rows = m - 128 * i;
                tile = {Experts, 128 * i, rows < 128 ? rows : 128};
                require(rows > 0, "shared descriptor rows");
            } else {
                unsigned lo = 0, hi = unsigned(plan.ends.size());
                while (lo < hi) {
                    unsigned mid = (lo + hi) / 2;
                    if (plan.ends[mid] <= unit)
                        lo = mid + 1;
                    else
                        hi = mid;
                }
                require(lo < plan.ends.size(), "descriptor lookup");
                first = lo ? plan.ends[lo - 1] : 0;
                tile = plan.tiles[lo];
            }
            unsigned rows = tile.rows;
            require(rows > 0 && rows <= 128, "task descriptor rows");
            Shape s = a36_shape(rows, projections == 2);
            unsigned x = unsigned((id - u64(first) * stripes) * s.bn);
            if (x >= n) {
                ++st.skipped;
                continue;
            }
            ++st.tasks;
            require(x < n && x % s.bn == 0, "task column start");
            unsigned staged = 16 * ((rows + 15) / 16);
            require(staged <= s.rows, "staged rows");
            (void)blocks;
            visit_waves(s, [&](unsigned, unsigned base, unsigned bc, unsigned frags,
                               bool active) {
                if (!active || base >= rows) return;
                require(base + 15 < staged, "band read outside staged rows");
                if (x + bc >= n) return;
                for (unsigned j = 0; j < frags; ++j) {
                    unsigned fcol = x + bc + 16 * j;
                    require(fcol + 15 < n, "fragment column clip");
                    for (unsigned row = base; row < std::min(base + 16, rows); ++row) {
                        unsigned pos = tile.begin + row;
                        require(pos < rows_total, "row position");
                        require(owner[pos] == tile.id, "descriptor expert mismatch");
                        auto &slot = seen[size_t(pos) * chunks + fcol / 16];
                        require(!slot, "fragment duplicate");
                        slot = 1;
                        ++st.cells;
                    }
                }
            });
        }
    }
    require(st.tasks + st.skipped == tasks_total, "task accounting");
    for (unsigned char v : seen) require(v == 1, "fragment missing");
    require(st.cells == u64(rows_total) * chunks, "fragment cell count");
    return st;
}

static void test_schedule_coverage(const Routes &r, const Plan &p) {
    check_plan(r, p);
    Plan sp = build_plan(vector<unsigned>{0, r.m}, 1, Experts);
    require(sp.tiles.size() == hm::grouped_bm128_descriptors(r.m), "shared plan count");
    require(sp.ends.size() == sp.tiles.size(), "shared plan ends");
    unsigned units = 0;
    for (size_t i = 0; i < sp.tiles.size(); ++i) {
        unsigned rows = r.m - 128 * unsigned(i);
        unsigned expected_rows = std::min(128u, rows);
        require(sp.tiles[i].id == Experts && sp.tiles[i].begin == 128 * unsigned(i) &&
                    sp.tiles[i].rows == expected_rows,
                "shared arithmetic descriptor");
        unsigned first = 2 * unsigned(i);
        require(first == units, "shared unit prefix");
        units += hm::grouped_bm128_tile_units(expected_rows);
        require(sp.ends[i] == units, "shared unit end");
    }
    require(hm::grouped_bm128_expert_units(r.m) == units, "shared total units");
    audit_tasks(r, p, false, 2, 768, 160);
    audit_tasks(r, p, false, 1, 5120, 24);
    audit_tasks(r, p, true, 2, 768, 160);
    audit_tasks(r, p, true, 1, 5120, 24);
    // Clipped N tiles, out-of-range starts and partial depth panels.
    audit_tasks(r, p, false, 2, 96, 5);
    audit_tasks(r, p, false, 1, 160, 3);
    audit_tasks(r, p, true, 2, 96, 5);
    audit_tasks(r, p, true, 1, 160, 3);
    audit_tasks(r, p, false, 1, 32, 1);
    audit_tasks(r, p, true, 1, 32, 1);
}

// ---------------------------------------------------------------------------
// Bit-exact accumulation models: baseline BM16/32/64 vs A36 BM128.

enum class Model { Baseline, A36 };
enum class Fault { none, k64, swap_bands, reverse_order, drop_loaders };

struct SimGroup {
    array<float, 32> x{};
    float scale = 0.f;
};

static uint8_t raw_scale_byte(unsigned expert, unsigned matrix, unsigned col,
                              unsigned group, unsigned blocks, bool shared) {
    unsigned index = shared ? (col / 32) * blocks + group : col * blocks + group;
    return uint8_t(117 + mix((expert * 3 + matrix) * 65537u + index * 17u + 5u) % 10u);
}

static array<unsigned, 4> weight_words(unsigned expert, unsigned matrix, unsigned col,
                                       unsigned group, unsigned half, bool shared) {
    unsigned key = mix((((expert * 3 + matrix) * 65537u + col) * 131u + group) * 7u + half);
    array<unsigned, 4> w{};
    for (unsigned i = 0; i < 4; ++i) w[i] = mix(key + i * 0x9e3779b9u + 0x1234567u);
    if (shared)
        for (unsigned &v : w) v &= 0x7e7e7e7eu;
    return w;
}

static void decode_fp4_words(const array<unsigned, 4> &w, float *out) {
    unsigned k = 0;
    for (unsigned i = 0; i < 4; ++i) {
        auto a = hm::fp4_bf16<false, true>(w[i]);
        auto d = hm::fp4_bf16<true, true>(w[i]);
        for (unsigned pair : {a.lo, a.hi, d.lo, d.hi}) {
            out[k++] = hm::expand(uint16_t(pair & 0xffff));
            out[k++] = hm::expand(uint16_t(pair >> 16));
        }
    }
    require(k == 32, "fp4 decode");
}

static void decode_fp8_word(unsigned word, float *out) {
    auto p = hm::fp8_bf16x4(word);
    for (unsigned pair : {p.lo, p.hi}) {
        *out++ = hm::expand(uint16_t(pair & 0xffff));
        *out++ = hm::expand(uint16_t(pair >> 16));
    }
}

struct U2Tables {
    vector<SmallScales> tables; // [expert * 3 + matrix]
    unsigned experts = 0;
    unsigned w13_blocks = 0, w2_blocks = 0, hidden = 0, k = 0;
    explicit U2Tables(unsigned m_experts, unsigned k_dim, unsigned h_dim)
        : tables(size_t(m_experts) * 3), experts(m_experts), w13_blocks(k_dim / 32),
          w2_blocks(h_dim / 32), hidden(h_dim), k(k_dim) {
        for (unsigned e = 0; e < m_experts; ++e) {
            for (unsigned mat = 0; mat < 3; ++mat) {
                unsigned n_cols = mat == 2 ? k_dim : h_dim;
                unsigned blocks = mat == 2 ? w2_blocks : w13_blocks;
                vector<uint8_t> raw(size_t(n_cols) * blocks);
                for (unsigned col = 0; col < n_cols; ++col)
                    for (unsigned g = 0; g < blocks; ++g)
                        raw[size_t(col) * blocks + g] = raw_scale_byte(e, mat, col, g, blocks, false);
                tables[size_t(e) * 3 + mat] = SmallScales(raw);
            }
        }
    }
    unsigned code(unsigned expert, unsigned matrix, unsigned col, unsigned group,
                  unsigned blocks) const {
        const auto &t = tables[size_t(expert) * 3 + matrix];
        size_t index = hm::grouped_bm128_scale_index(false, col, group, blocks);
        unsigned word = t.codes[index / 16];
        return hm::unpack_scale2(t.view(), index, word);
    }
};

struct WGroup {
    array<float, 32> x{};
    float scale = 0.f;
};

static float finish_hidden_host(float gate, float up, float route) {
    require(std::isfinite(hm::expand(hm::bf16(gate))) &&
                std::isfinite(hm::expand(hm::bf16(up))),
            "nonfinite gate/up");
    return hm::expand(hm::bf16(hm::projected_swiglu(gate, up) * route));
}

static vector<SimGroup> quantize_input(unsigned m, unsigned k, bool shared_scale) {
    unsigned blocks = k / 32;
    vector<SimGroup> out(size_t(m) * blocks);
    for (unsigned r = 0; r < m; ++r)
        for (unsigned b = 0; b < blocks; ++b) {
            float raw[32];
            for (unsigned j = 0; j < 32; ++j) {
                unsigned v = mix((r * blocks + b) * 131u + j * 17u + 9u) % 4097u;
                raw[j] = hm::expand(hm::bf16((int(v) - 2048) * 0x1p-11f));
            }
            float peak = 0.f;
            for (float v : raw) peak = std::fmax(peak, std::fabs(v));
            float sc = hm::activation_scale(std::fmax(peak, 1.e-4f));
            float inv = hm::inverse_activation_scale(sc);
            SimGroup &g = out[size_t(r) * blocks + b];
            for (unsigned j = 0; j < 32; ++j)
                g.x[j] = hm::expand(hm::round_e4m3(raw[j] * inv));
            g.scale = shared_scale ? sc : hm::mx_group_scale(sc);
        }
    return out;
}

static float dot32(const float *a, const float *b) {
    float v = 0.f;
    for (unsigned j = 0; j < 32; ++j) v += a[j] * b[j];
    return v;
}

struct Task {
    hm::ExpertTile tile;
    unsigned start;
};

static vector<Task> make_tasks(Model model, const Routes &r, const Plan &plan,
                               bool first, bool shared, unsigned n) {
    vector<Task> tasks;
    if (model == Model::Baseline) {
        unsigned bm = shared ? 64 : hm::expert_rows(r.m, Experts);
        unsigned bn = (!first && bm <= 32) ? 128 : 64;
        if (shared) {
            for (unsigned y = 0; 64 * y < r.m; ++y) {
                hm::ExpertTile t{Experts, 64 * y, std::min(64u, r.m - 64 * y)};
                for (unsigned x = 0; x < n; x += bn) tasks.push_back({t, x});
            }
        } else {
            for (unsigned e = 0; e < Experts; ++e)
                for (unsigned pos = r.offsets[e]; pos < r.offsets[e + 1]; pos += bm) {
                    hm::ExpertTile t = hm::expert_tile(e, pos, r.offsets[e + 1], bm);
                    for (unsigned x = 0; x < n; x += bn) tasks.push_back({t, x});
                }
        }
        return tasks;
    }
    unsigned stripes = (n + 127) / 128;
    if (shared) {
        unsigned total = hm::grouped_bm128_expert_units(r.m);
        for (unsigned unit = 0; unit < total; ++unit) {
            unsigned i = unit / 2, first_unit = 2 * i;
            unsigned rows = r.m - 128 * i;
            hm::ExpertTile t{Experts, 128 * i, std::min(128u, rows)};
            unsigned bn = hm::grouped_bm128_bn(hm::grouped_bm128_round_rows(t.rows));
            for (unsigned stripe = 0; stripe < stripes; ++stripe) {
                unsigned id = unit * stripes + stripe;
                unsigned x = (id - first_unit * stripes) * bn;
                if (x < n) tasks.push_back({t, x});
            }
        }
    } else {
        for (size_t i = 0; i < plan.tiles.size(); ++i) {
            hm::ExpertTile t = plan.tiles[i];
            unsigned first_unit = i ? plan.ends[i - 1] : 0;
            unsigned bn = hm::grouped_bm128_bn(hm::grouped_bm128_round_rows(t.rows));
            for (unsigned unit = first_unit; unit < plan.ends[i]; ++unit)
                for (unsigned stripe = 0; stripe < stripes; ++stripe) {
                    unsigned id = unit * stripes + stripe;
                    unsigned x = (id - first_unit * stripes) * bn;
                    if (x < n) tasks.push_back({t, x});
                }
        }
    }
    return tasks;
}

struct SimResult {
    vector<float> gate, up, sgate, sup, down, sdown, y;
    vector<SimGroup> mid, smid;
    vector<uint16_t> slots;
};

// Builds one staged weight panel for the current task/z panel.
static void build_weight_panel(WGroup &dst, bool shared, const U2Tables *u2,
                               unsigned expert, unsigned matrix, unsigned col, unsigned blocks,
                               unsigned group, unsigned c_local, unsigned b,
                               const Shape &shape, unsigned tile_rows, Fault fault) {
    dst = WGroup{};
    bool drop0 = false, drop1 = false;
    if (fault == Fault::drop_loaders && shape.rows == 64) {
        unsigned A = shape.bn / shape.wave_cols;
        auto dropped = [&](unsigned h) {
            unsigned F = shared ? 2u : 1u;
            unsigned entries = shape.bn * shape.depth * F;
            unsigned i = (c_local * shape.depth + b) * F + h;
            if (i >= entries) return false;
            unsigned t = i % 256;
            unsigned wave = t / 32;
            return 16 * (wave / A) >= tile_rows;
        };
        if (shared) {
            drop0 = dropped(0);
            drop1 = dropped(1);
        } else {
            drop0 = dropped(0);
        }
    }
    if (!shared) {
        if (drop0) return;
        auto words = weight_words(expert, matrix, col, group, 0, false);
        decode_fp4_words(words, dst.x.data());
        unsigned code;
        if (u2) {
            code = u2->code(expert, matrix, col, group, blocks);
        } else {
            code = raw_scale_byte(expert, matrix, col, group, blocks, false);
        }
        require(code != 255, "invalid synthetic MX scale");
        dst.scale = hm::scale(uint8_t(code));
        return;
    }
    if (!drop0) {
        auto words = weight_words(expert, matrix, col, group, 0, true);
        for (unsigned i = 0; i < 4; ++i) decode_fp8_word(words[i], dst.x.data() + i * 4);
    }
    if (!drop1) {
        auto words = weight_words(expert, matrix, col, group, 1, true);
        for (unsigned i = 0; i < 4; ++i)
            decode_fp8_word(words[i], dst.x.data() + 16 + i * 4);
    }
    if (!drop0) {
        unsigned code = raw_scale_byte(expert, matrix, col, group, blocks, true);
        require(code != 255, "invalid synthetic FP8 scale");
        dst.scale = hm::scale(uint8_t(code));
    }
}

template <Model MK, bool First, bool Shared>
static void accumulate(const Routes &r, const Plan &plan, unsigned m, unsigned n_cols,
                       unsigned blocks, unsigned act_blocks, const vector<SimGroup> &act,
                       bool route_input, const U2Tables *u2, Fault fault,
                       vector<float> &out0, vector<float> *out1) {
    unsigned rows_total = Shared ? m : 6 * m;
    out0.assign(size_t(rows_total) * n_cols, 0.f);
    if (out1) out1->assign(size_t(rows_total) * n_cols, 0.f);
    vector<unsigned char> seen(size_t(rows_total) * n_cols, 0);
    vector<Task> tasks = make_tasks(MK, r, plan, First, Shared, n_cols);
    unsigned Q = First ? 2u : 1u;
    vector<float> *alt_out = out1 ? out1 : &out0;
    vector<WGroup> panel;
    panel.reserve(2 * 4 * 128);
    for (const Task &task : tasks) {
        Shape s = MK == Model::A36 ? a36_shape(task.tile.rows, First)
                                   : baseline_shape(m, First, Shared);
        panel.resize(size_t(Q) * s.depth * s.bn);
        unsigned depth = s.depth;
        for (unsigned z = 0; z < blocks; z += depth) {
            unsigned dp = std::min(depth, blocks - z);
            for (unsigned q = 0; q < Q; ++q) {
                unsigned matrix = First ? q : 2u;
                for (unsigned b = 0; b < dp; ++b)
                    for (unsigned c = 0; c < s.bn; ++c) {
                        unsigned col = task.start + c;
                        if (col >= n_cols) continue;
                        build_weight_panel(panel[(q * depth + b) * s.bn + c], Shared, u2,
                                           task.tile.id, matrix, col, blocks, z + b, c, b, s,
                                           task.tile.rows, fault);
                    }
            }
            bool merge = MK == Model::A36 && fault == Fault::k64 && !Shared && depth == 2;
            visit_waves(s, [&](unsigned, unsigned base, unsigned bc, unsigned frags,
                               bool active) {
                if (!active || base >= task.tile.rows) return;
                if (task.start + bc >= n_cols) return;
                for (unsigned j = 0; j < frags; ++j)
                    for (unsigned d = 0; d < 8; ++d)
                        for (unsigned half = 0; half < 2; ++half) {
                            unsigned row = base + 2 * d + half;
                            if (row >= task.tile.rows) continue;
                            unsigned pos = task.tile.begin + row;
                            unsigned input_row = route_input ? r.jobs[pos] / TopK : pos;
                            for (unsigned lane = 0; lane < 16; ++lane) {
                                unsigned c = bc + 16 * j + lane;
                                unsigned col = task.start + c;
                                if (col >= n_cols) continue;
                                unsigned dest = pos;
                                if constexpr (MK == Model::A36)
                                    if (fault == Fault::swap_bands && task.tile.rows >= 32 &&
                                        row < 32)
                                        dest = task.tile.begin + (row ^ 16);
                                size_t idx = size_t(dest) * n_cols + col;
                                if (z == 0) {
                                    require(!seen[idx], "duplicate output owner");
                                    seen[idx] = 1;
                                }
                                for (unsigned q = 0; q < Q; ++q) {
                                    vector<float> &out = q ? *alt_out : out0;
                                    float acc = out[idx];
                                    if (merge && dp == 2) {
                                        const SimGroup &a0 =
                                            act[size_t(input_row) * act_blocks + z];
                                        const SimGroup &a1 =
                                            act[size_t(input_row) * act_blocks + z + 1];
                                        const WGroup &w0 =
                                            panel[(q * depth + 0) * s.bn + c];
                                        const WGroup &w1 =
                                            panel[(q * depth + 1) * s.bn + c];
                                        float part = dot32(a0.x.data(), w0.x.data()) +
                                                     dot32(a1.x.data(), w1.x.data());
                                        part = std::rint(part);
                                        float scaled = part * a0.scale;
                                        acc = std::fmaf(scaled, w0.scale, acc);
                                    } else {
                                        for (unsigned b = 0; b < dp; ++b) {
                                            const SimGroup &a =
                                                act[size_t(input_row) * act_blocks + z + b];
                                            const WGroup &w =
                                                panel[(q * depth + b) * s.bn + c];
                                            float part = dot32(a.x.data(), w.x.data());
                                            if (!Shared) part = std::rint(part);
                                            float scaled = part * a.scale;
                                            acc = std::fmaf(scaled, w.scale, acc);
                                        }
                                    }
                                    out[idx] = acc;
                                }
                            }
                        }
            });
        }
    }
    for (unsigned char v : seen) require(v == 1, "numeric output coverage");
}

static vector<SimGroup> quantize_mid(const vector<float> &gate, const vector<float> &up,
                                     unsigned rows, unsigned hidden, bool shared,
                                     const Routes *routes) {
    unsigned groups = hidden / 32;
    vector<SimGroup> mid(size_t(rows) * groups);
    for (unsigned pos = 0; pos < rows; ++pos) {
        float route = shared ? 1.f : routes->routes[routes->jobs[pos]];
        for (unsigned g = 0; g < groups; ++g) {
            float v[32];
            float peak = 0.f;
            for (unsigned j = 0; j < 32; ++j) {
                unsigned col = g * 32 + j;
                v[j] = finish_hidden_host(gate[size_t(pos) * hidden + col],
                                          up[size_t(pos) * hidden + col], route);
                require(std::isfinite(v[j]), "finite hidden");
                peak = std::fmax(peak, std::fabs(v[j]));
            }
            float sc = hm::activation_scale(std::fmax(peak, 1.e-4f));
            float inv = hm::inverse_activation_scale(sc);
            SimGroup &out = mid[size_t(pos) * groups + g];
            for (unsigned j = 0; j < 32; ++j)
                out.x[j] = hm::expand(hm::round_e4m3(v[j] * inv));
            out.scale = shared ? sc : hm::mx_group_scale(sc);
        }
    }
    return mid;
}

static void finalize(const Routes &r, unsigned k, const vector<float> &down,
                     const vector<float> &sdown, bool reverse_order, vector<uint16_t> &slots,
                     vector<float> &y) {
    unsigned m = r.m;
    slots.assign(size_t(6 * m) * k, 0);
    for (unsigned pos = 0; pos < 6 * m; ++pos) {
        unsigned job = r.jobs[pos];
        for (unsigned col = 0; col < k; ++col) {
            float v = down[size_t(pos) * k + col];
            require(std::isfinite(v), "finite down");
            uint16_t b = hm::bf16(v);
            require((b & 0x7f80) != 0x7f80, "finite down bf16");
            slots[size_t(job) * k + col] = b;
        }
    }
    y.assign(size_t(m) * k, 0.f);
    for (unsigned pos = 0; pos < m; ++pos) {
        unsigned order = r.order[pos];
        for (unsigned col = 0; col < k; ++col) {
            float sum = 0.f;
            for (unsigned e = 0; e < 6; ++e) {
                unsigned ke = reverse_order ? 5 - e : e;
                unsigned slot = (order >> (3 * ke)) & 7;
                size_t src_i = size_t(6 * pos + slot) * k + col;
                sum += hm::expand(slots[src_i]);
            }
            float v = hm::expand(hm::bf16(sdown[size_t(pos) * k + col]));
            require(std::isfinite(v), "finite shared down");
            float out = sum + v;
            require(std::isfinite(out), "finite reduction");
            y[size_t(pos) * k + col] = out;
        }
    }
}

template <Model MK>
static SimResult simulate(const Routes &r, unsigned k, unsigned h, const Plan &plan,
                          const U2Tables *u2, Fault fault) {
    unsigned m = r.m;
    SimResult out;
    vector<SimGroup> input_r = quantize_input(m, k, false);
    vector<SimGroup> input_s = quantize_input(m, k, true);
    accumulate<MK, true, false>(r, plan, m, h, k / 32, k / 32, input_r, true, u2, fault,
                                out.gate, &out.up);
    accumulate<MK, true, true>(r, plan, m, h, k / 32, k / 32, input_s, false, u2, fault,
                               out.sgate, &out.sup);
    out.mid = quantize_mid(out.gate, out.up, 6 * m, h, false, &r);
    out.smid = quantize_mid(out.sgate, out.sup, m, h, true, nullptr);
    accumulate<MK, false, false>(r, plan, m, k, h / 32, h / 32, out.mid, false, u2, fault,
                                 out.down, nullptr);
    accumulate<MK, false, true>(r, plan, m, k, h / 32, h / 32, out.smid, false, u2, fault,
                                out.sdown, nullptr);
    finalize(r, k, out.down, out.sdown,
             MK == Model::A36 && fault == Fault::reverse_order, out.slots, out.y);
    return out;
}

static u64 diff_floats(const vector<float> &a, const vector<float> &b) {
    require(a.size() == b.size(), "float size");
    u64 d = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        require(std::isfinite(a[i]) && std::isfinite(b[i]), "finite compare");
        d += hm::bits(a[i]) != hm::bits(b[i]);
    }
    return d;
}

static u64 diff_groups(const vector<SimGroup> &a, const vector<SimGroup> &b) {
    require(a.size() == b.size(), "group size");
    u64 d = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        d += hm::bits(a[i].scale) != hm::bits(b[i].scale);
        for (unsigned j = 0; j < 32; ++j)
            d += hm::bits(a[i].x[j]) != hm::bits(b[i].x[j]);
    }
    return d;
}

static u64 diff_slots(const vector<uint16_t> &a, const vector<uint16_t> &b) {
    require(a.size() == b.size(), "slot size");
    u64 d = 0;
    for (size_t i = 0; i < a.size(); ++i) d += a[i] != b[i];
    return d;
}

struct FormDiff {
    u64 gate = 0, up = 0, sgate = 0, sup = 0, down = 0, sdown = 0;
    u64 mid = 0, smid = 0, slots = 0, y = 0;
    u64 total() const {
        return gate + up + sgate + sup + down + sdown + mid + smid + slots + y;
    }
};

static FormDiff compare(const SimResult &a, const SimResult &b) {
    FormDiff d;
    d.gate = diff_floats(a.gate, b.gate);
    d.up = diff_floats(a.up, b.up);
    d.sgate = diff_floats(a.sgate, b.sgate);
    d.sup = diff_floats(a.sup, b.sup);
    d.down = diff_floats(a.down, b.down);
    d.sdown = diff_floats(a.sdown, b.sdown);
    d.mid = diff_groups(a.mid, b.mid);
    d.smid = diff_groups(a.smid, b.smid);
    d.slots = diff_slots(a.slots, b.slots);
    d.y = diff_floats(a.y, b.y);
    return d;
}

// ---------------------------------------------------------------------------
// Test drivers.

static void test_partial_descriptors() {
    for (unsigned jobs = 0; jobs <= 129; ++jobs) {
        vector<hm::ExpertTile> tiles(hm::grouped_bm128_descriptors(jobs));
        vector<unsigned> ends(tiles.size());
        unsigned made = hm::grouped_bm128_expert_tiles(7, 100, 100 + jobs, tiles.data());
        unsigned made_ends =
            hm::grouped_bm128_expert_ends(7, 100, 100 + jobs, 5, ends.data());
        require(made == tiles.size() && made_ends == tiles.size(), "partial descriptors");
        require(hm::grouped_bm128_expert_units(jobs) ==
                    (ends.empty() ? 0u : ends.back() - 5),
                "partial units");
        unsigned covered = 0;
        for (size_t i = 0; i < tiles.size(); ++i) {
            require(tiles[i].id == 7, "partial expert");
            require(tiles[i].begin == 100 + covered, "partial begin");
            require(tiles[i].rows >= 1 && tiles[i].rows <= 128, "partial rows");
            require(tiles[i].rows == std::min(128u, jobs - covered), "partial split");
            covered += tiles[i].rows;
            if (i) require(ends[i] == ends[i - 1] + hm::grouped_bm128_tile_units(tiles[i].rows),
                           "partial unit increment");
        }
        require(covered == jobs, "partial coverage");
        require(!tiles.empty() || ends.empty(), "empty descriptors");
        require(jobs || (!made && !made_ends), "empty expert");
    }
    require(hm::grouped_bm128_expert_tiles(1, 0, 0, nullptr) == 0, "empty tile count");
    require(hm::grouped_bm128_expert_ends(1, 0, 0, 0, nullptr) == 0, "empty ends count");
    // 128-job boundaries split into 128 + 1 and stay within two units max.
    vector<hm::ExpertTile> tiles(hm::grouped_bm128_descriptors(129));
    unsigned n = hm::grouped_bm128_expert_tiles(0, 0, 129, tiles.data());
    require(n == 2 && tiles[0].rows == 128 && tiles[1].rows == 1, "129 split");
    vector<unsigned> ends(2);
    hm::grouped_bm128_expert_ends(0, 0, 129, 0, ends.data());
    require(ends[0] == 2 && ends[1] == 3, "129 units");
    require(hm::grouped_bm128_expert_units(128) == 2 &&
                hm::grouped_bm128_expert_units(129) == 3 &&
                hm::grouped_bm128_expert_units(256) == 4,
            "unit split boundaries");
    require(hm::grouped_bm128_expert_units(32) == 1 &&
                hm::grouped_bm128_expert_units(33) == 2,
            "unit threshold");
}

static void test_validation_controls() {
    require(hm::expert_order(array<unsigned, 6>{0, 1, 2, 3, 4, 4}.data(), Experts) ==
                UINT32_MAX,
            "duplicate route rejected");
    require(hm::expert_order(array<unsigned, 6>{0, 1, 2, 3, 4, Experts}.data(), Experts) ==
                UINT32_MAX,
            "out-of-range route rejected");
    require(hm::valid_span(0, 0, 1, 1, 6), "valid first span");
    require(!hm::valid_span(0, 1, 2, 2, 6), "first span must start at zero");
    require(!hm::valid_span(1, 2, 1, 2, 6), "reverse span");
    require(!hm::valid_span(0, 0, 3, 1, 6), "span exceeds topk");
    require(!hm::valid_span(5, 0, 5, 1, 6), "last span must end at 6M");
    require(hm::tile_limit(1024, Experts) >= 1 &&
                hm::tile_capacity(1024, Experts) >= hm::tile_limit(1024, Experts),
            "capacity bounds");
}

static void test_numeric_case(unsigned m, bool skew, unsigned k, unsigned h,
                              const char *label) {
    Routes r(m, skew);
    Plan plan = build_plan(r.offsets, Experts);
    check_plan(r, plan);
    SimResult base = simulate<Model::Baseline>(r, k, h, plan, nullptr, Fault::none);
    SimResult a36 = simulate<Model::A36>(r, k, h, plan, nullptr, Fault::none);
    FormDiff d = compare(base, a36);
    require(d.total() == 0, "A36 bit-exact parity");
    std::printf("parity %-10s M=%4u %c K=%4u H=%3u tiles=%zu units=%u\n",
                label, m, skew ? 'S' : 'U', k, h, plan.tiles.size(),
                plan.ends.empty() ? 0u : plan.ends.back());
}

static void test_u2_parity() {
    unsigned k = 96, h = 64;
    Routes r(40, true);
    Plan plan = build_plan(r.offsets, Experts);
    U2Tables u2(Experts, k, h);
    SimResult base_raw = simulate<Model::Baseline>(r, k, h, plan, nullptr, Fault::none);
    SimResult a36_raw = simulate<Model::A36>(r, k, h, plan, nullptr, Fault::none);
    SimResult base_u2 = simulate<Model::Baseline>(r, k, h, plan, &u2, Fault::none);
    SimResult a36_u2 = simulate<Model::A36>(r, k, h, plan, &u2, Fault::none);
    require(compare(base_raw, a36_raw).total() == 0, "raw parity");
    require(compare(base_raw, base_u2).total() == 0, "baseline raw/U2 parity");
    require(compare(a36_raw, a36_u2).total() == 0, "A36 raw/U2 parity");
    require(compare(base_u2, a36_u2).total() == 0, "A36 U2 parity");
    std::printf("u2-parity M=40 S K=96 H=64 tables=%zu\n", u2.tables.size());

    // M=72 skew gives an R=128 W13 tile that runs as two 64-row passes.
    Routes r128(72, true);
    Plan plan128 = build_plan(r128.offsets, Experts);
    SimResult base128 = simulate<Model::Baseline>(r128, k, h, plan128, nullptr, Fault::none);
    SimResult raw128 = simulate<Model::A36>(r128, k, h, plan128, nullptr, Fault::none);
    SimResult u2_128 = simulate<Model::A36>(r128, k, h, plan128, &u2, Fault::none);
    require(compare(base128, raw128).total() == 0, "R128 raw parity");
    require(compare(base128, u2_128).total() == 0, "R128 U2 parity");
    std::printf("u2-parity-r128 M=72 S K=96 H=64 tiles=%zu units=%u\n",
                plan128.tiles.size(), plan128.ends.back());
}

static void test_fault_controls() {
    unsigned k = 160, h = 96;
    Routes skew(72, true);
    Plan plan = build_plan(skew.offsets, Experts);
    SimResult base = simulate<Model::Baseline>(skew, k, h, plan, nullptr, Fault::none);
    {
        SimResult bad = simulate<Model::A36>(skew, k, h, plan, nullptr, Fault::k64);
        FormDiff d = compare(base, bad);
        require(d.total() > 0 && d.down > 0, "k64 fault escaped");
        std::printf("fault k64 W2=%llu Y=%llu\n", (unsigned long long)d.down,
                    (unsigned long long)d.y);
    }
    {
        SimResult bad = simulate<Model::A36>(skew, k, h, plan, nullptr, Fault::swap_bands);
        FormDiff d = compare(base, bad);
        require(d.total() > 0, "swap_bands fault escaped");
        std::printf("fault swap W1=%llu W2=%llu Y=%llu\n", (unsigned long long)(d.gate + d.up),
                    (unsigned long long)d.down, (unsigned long long)d.y);
    }
    {
        SimResult bad =
            simulate<Model::A36>(skew, k, h, plan, nullptr, Fault::reverse_order);
        FormDiff d = compare(base, bad);
        require(d.total() > 0 && d.y > 0 && d.gate == 0 && d.up == 0 && d.sgate == 0 &&
                    d.sup == 0 && d.down == 0 && d.sdown == 0 && d.mid == 0 &&
                    d.smid == 0 && d.slots == 0,
                "reverse_route_order fault escaped");
        std::printf("fault reverse Y=%llu\n", (unsigned long long)d.y);
    }
    {
        // R64 tile with rows=40: suppressing loaders owned by inactive wave 6/7
        // must corrupt the active bands of the shared expert.
        unsigned k2 = 96, h2 = 64;
        Routes r40(40, true);
        Plan p40 = build_plan(r40.offsets, Experts);
        SimResult good = simulate<Model::Baseline>(r40, k2, h2, p40, nullptr, Fault::none);
        SimResult normal = simulate<Model::A36>(r40, k2, h2, p40, nullptr, Fault::none);
        require(compare(good, normal).total() == 0, "drop loader control baseline");
        SimResult bad =
            simulate<Model::A36>(r40, k2, h2, p40, nullptr, Fault::drop_loaders);
        FormDiff d = compare(good, bad);
        require(d.total() > 0 && (d.sgate + d.sup + d.smid + d.sdown + d.y) > 0,
                "drop_loaders fault escaped");
        std::printf("fault drop_loaders shared=%llu Y=%llu\n",
                    (unsigned long long)(d.sgate + d.sup + d.smid + d.sdown),
                    (unsigned long long)d.y);
    }
}

static void test_geometry_cases() {
    // Named edge cases, both routing laws, full-width coverage.
    for (unsigned m : {65u, 72u, 128u, 512u, 1024u, 4096u}) {
        for (bool skew : {false, true}) {
            Routes r(m, skew);
            Plan p = build_plan(r.offsets, Experts);
            check_plan(r, p);
            std::printf("plan M=%4u %c tiles=%zu units=%u limit=%u\n", m,
                        skew ? 'S' : 'U', p.tiles.size(), p.ends.back(),
                        hm::tile_limit(m, Experts));
            test_schedule_coverage(r, p);
        }
    }
    for (unsigned m : {1u, 17u, 33u, 129u, 1025u}) {
        Routes r(m, true);
        Plan p = build_plan(r.offsets, Experts);
        test_schedule_coverage(r, p);
    }
}

int main() {
    test_partial_descriptors();
    test_geometry();
    test_scale_and_index();
    test_validation_controls();
    test_geometry_cases();

    unsigned full_ok = 0;
    auto run = [&](unsigned m, bool skew, unsigned k, unsigned h, const char *label) {
        test_numeric_case(m, skew, k, h, label);
        ++full_ok;
    };
    for (unsigned m : {65u, 72u, 128u})
        for (bool skew : {false, true}) run(m, skew, 160, 96, "edge");
    for (bool skew : {false, true}) run(512, skew, 64, 32, "mid");
    for (bool skew : {false, true}) run(1025, skew, 32, 32, "bm32");
    for (unsigned m : {1024u, 4096u})
        for (bool skew : {false, true}) run(m, skew, 32, 32, "large");
    run(1, false, 5120, 768, "full");
    run(24, true, 96, 64, "r32");
    run(40, true, 96, 64, "r64");
    run(129, true, 96, 64, "split");
    test_u2_parity();
    test_fault_controls();
    std::printf("OK host cases=%u\n", full_ok);
    return 0;
}
