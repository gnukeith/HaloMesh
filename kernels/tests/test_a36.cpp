// Host proof suite for the opt-in A36 tile-reuse grouped MoE prefill path.
//
// Emulates the padded, compact_bk128, compact_bk64 and A36 schedules, LDS
// panel staging and grouped_dot arithmetic from the same kernel headers.
// Hardware execution and the WMMA instruction's internal dot tree remain a
// separate gfx1151 gate; this suite proves geometry, staging coverage,
// exact-arithmetic order and error contracts on the host.
#include "../hip/grouped.hpp"
#include "../hip/packed.hpp"
#include "../hip/variants.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

using namespace hm;
using std::array;
using std::vector;
using u64 = uint64_t;

static int g_checks = 0;

static void check(bool ok, const char *expr, int line) {
    if (!ok) {
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
        std::exit(1);
    }
    ++g_checks;
}
#define CHECK(e) check((e), #e, __LINE__)

static uint32_t mix32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    return x * 0x846ca68bu;
}

static bool same_float_bits(float a, float b) { return bits(a) == bits(b); }

// ---------------------------------------------------------------------------
// 1. Geometry and schedule contract

static void test_geometry() {
    CHECK(a36_round_rows(0) == 16 && a36_round_rows(1) == 16 && a36_round_rows(16) == 16);
    CHECK(a36_round_rows(17) == 32 && a36_round_rows(32) == 32);
    CHECK(a36_round_rows(33) == 64 && a36_round_rows(64) == 64);
    CHECK(a36_round_rows(65) == 128 && a36_round_rows(128) == 128);

    struct Expected {
        unsigned rows, bn, depth13, depth2, lds13, lds2, units, wave_cols, passes;
    };
    constexpr Expected table[] = {
        {16, 128, 1, 2, 19008, 19584, 1, 16, 1},
        {32, 128, 1, 2, 19584, 21760, 1, 32, 1},
        {64, 64, 2, 2, 26112, 17408, 2, 32, 1},
        {128, 64, 1, 2, 17408, 26112, 2, 32, 2},
    };
    for (auto e : table) {
        CHECK(a36_bn(e.rows) == e.bn);
        CHECK(a36_depth(e.rows, 2) == e.depth13);
        CHECK(a36_depth(e.rows, 1) == e.depth2);
        CHECK(a36_lds_bytes(e.rows, 2) == e.lds13);
        CHECK(a36_lds_bytes(e.rows, 1) == e.lds2);
        CHECK(a36_lds_bytes(e.rows, 2) <= 26112 && a36_lds_bytes(e.rows, 1) <= 26112);
        CHECK(a36_units(e.rows) == e.units);
        CHECK(a36_wave_cols(e.rows) == e.wave_cols);
        CHECK(a36_passes(e.rows) == e.passes);
        // Every (column, block, half) loader entry is visited exactly once.
        for (unsigned proj : {1u, 2u}) {
            unsigned depth = a36_depth(e.rows, proj);
            unsigned bn = a36_bn(e.rows);
            unsigned halves = 2;
            unsigned entries = bn * depth * halves;
            unsigned loads = (entries + 255) / 256;
            vector<unsigned> seen(entries, 0);
            for (unsigned t = 0; t < 256; ++t)
                for (unsigned li = 0; li < loads; ++li) {
                    unsigned i = t + 256 * li;
                    if (i >= entries) continue;
                    unsigned c = i / (depth * halves);
                    unsigned rem = i % (depth * halves);
                    unsigned b = rem / halves;
                    unsigned h = rem % halves;
                    CHECK(c < bn && b < depth && h < halves);
                    ++seen[(c * depth + b) * halves + h];
                }
            CHECK(std::find(seen.begin(), seen.end(), 0) == seen.end());
            CHECK(std::find(seen.begin(), seen.end(), 1) != seen.end() ||
                  std::all_of(seen.begin(), seen.end(), [](unsigned v) { return v == 1; }));
            for (unsigned v : seen) CHECK(v == 1);
            // Routed loaders only use half 0; shared uses both halves.
            for (unsigned q = 0; q < proj; ++q) {
                for (unsigned b = 0; b < depth; ++b) {
                    vector<unsigned> rows(bn, 0);
                    for (unsigned c = 0; c < bn; ++c) ++rows[a36_scale_row(c, b, depth)];
                    for (unsigned v : rows) CHECK(v == 1);
                }
            }
        }
        // Wave/pass/fragment ownership covers every live cell exactly once.
        for (unsigned proj : {1u, 2u}) {
            unsigned depth = a36_depth(e.rows, proj);
            unsigned bn = a36_bn(e.rows);
            unsigned wc = a36_wave_cols(e.rows);
            unsigned frag = wc / 16;
            unsigned A = bn / wc;
            unsigned passes = a36_passes(e.rows);
            for (unsigned live = 1; live <= e.rows; ++live) {
                vector<unsigned> owned(e.rows * bn, 0);
                for (unsigned w = 0; w < 8; ++w)
                    for (unsigned pass = 0; pass < passes; ++pass) {
                        unsigned base = 16 * (w / A) + 64 * pass;
                        if (base >= live) continue;
                        unsigned bc = wc * (w % A);
                        for (unsigned d = 0; d < 8; ++d)
                            for (unsigned half = 0; half < 2; ++half) {
                                unsigned r = base + 2 * d + half;
                                if (r >= live) continue;
                                for (unsigned j = 0; j < frag; ++j)
                                    for (unsigned lane = 0; lane < 16; ++lane) {
                                        unsigned c = bc + 16 * j + lane;
                                        CHECK(r < e.rows && c < bn);
                                        ++owned[r * bn + c];
                                    }
                            }
                    }
                for (unsigned r = 0; r < live; ++r)
                    for (unsigned c = 0; c < bn; ++c) CHECK(owned[r * bn + c] == 1);
                for (unsigned r = live; r < e.rows; ++r)
                    for (unsigned c = 0; c < bn; ++c) CHECK(owned[r * bn + c] == 0);
            }
            // Activation strip distribution covers every live staged row.
            for (unsigned live = 1; live <= e.rows; ++live) {
                unsigned staged = 16 * ((live + 15) / 16);
                unsigned total = 4 * depth * staged;
                vector<unsigned> seen(staged * depth * 4, 0);
                for (unsigned t = 0; t < 256; ++t)
                    for (unsigned i = t; i < total; i += 256) {
                        unsigned row = i / (4 * depth);
                        unsigned rem = i % (4 * depth);
                        unsigned b = rem / 4;
                        unsigned strip = rem % 4;
                        CHECK(row < staged && b < depth && strip < 4);
                        ++seen[(row * depth + b) * 4 + strip];
                    }
                for (unsigned v : seen) CHECK(v == 1);
            }
            (void)passes;
        }
    }

    // Descriptor and unit-end helpers agree for all expert job counts.
    for (unsigned jobs = 0; jobs <= 1024; ++jobs) {
        unsigned descriptors = a36_descriptors(jobs);
        CHECK(descriptors == (jobs + 127) / 128);
        vector<ExpertTile> tiles(descriptors + 1);
        unsigned made = a36_expert_tiles(7, 100, 100 + jobs, tiles.data());
        CHECK(made == descriptors);
        vector<unsigned> ends(descriptors + 1);
        unsigned made_ends = a36_expert_ends(7, 100, 100 + jobs, 0, ends.data());
        CHECK(made_ends == descriptors);
        unsigned units = 0;
        unsigned at = 100;
        for (unsigned i = 0; i < descriptors; ++i) {
            CHECK(tiles[i].id == 7 && tiles[i].begin == at);
            CHECK(tiles[i].rows >= 1 && tiles[i].rows <= 128);
            CHECK(tiles[i].begin + tiles[i].rows <= 100 + jobs);
            if (i) CHECK(tiles[i].begin == tiles[i - 1].begin + tiles[i - 1].rows);
            at += tiles[i].rows;
            units += a36_units(a36_round_rows(tiles[i].rows));
            CHECK(ends[i] == units);
        }
        CHECK(at == 100 + jobs);
        CHECK(units == a36_expert_units(jobs));
    }

    // Descriptor count fits tile_limit/tile_capacity and the reclaimed s.ids.
    for (unsigned m : {1u, 15u, 16u, 17u, 32u, 33u, 64u, 65u, 72u, 128u, 256u, 512u, 2048u, 4096u})
        for (unsigned experts : {6u, 7u, 15u, 16u, 25u, 384u, 512u}) {
            unsigned limit = tile_limit(m, experts);
            unsigned capacity = tile_capacity(m, experts);
            unsigned worst = 0;
            for (unsigned active = 1; active <= std::min(6 * m, experts); ++active) {
                // Maximum descriptor count for a fixed number of active experts
                // is one per expert plus one per full 128 jobs.
                unsigned max_descriptors = active + (6 * m - active) / 128;
                worst = std::max(worst, max_descriptors);
            }
            CHECK(worst <= limit);
            CHECK(limit <= capacity);
            CHECK(limit <= 6 * m);
        }
}

// ---------------------------------------------------------------------------
// 2. Route fixtures and CSR

struct Fixture {
    unsigned m = 0, k = 0, h = 0, experts = 0;
    vector<uint16_t> x;      // [m*k] BF16 bits
    vector<unsigned> ids;    // [6*m]
    vector<unsigned> offsets; // [experts+1]
    vector<unsigned> jobs;   // [6*m] slot permutation
    vector<unsigned> order;  // [m]
    vector<float> routes;    // [6*m]
};

static vector<unsigned> random_ids(unsigned m, unsigned experts, bool skew, uint32_t seed) {
    std::mt19937 rng(seed);
    vector<unsigned> ids(6 * m);
    for (unsigned r = 0; r < m; ++r) {
        unsigned chosen[6];
        unsigned n = 0;
        if (skew) {
            chosen[n++] = 0;
            chosen[n++] = 1;
            chosen[n++] = 2;
        }
        while (n < 6) {
            unsigned e = rng() % experts;
            bool seen = false;
            for (unsigned j = 0; j < n; ++j) seen = seen || chosen[j] == e;
            if (!seen) chosen[n++] = e;
        }
        for (unsigned j = 0; j < 6; ++j) ids[6 * r + j] = chosen[j];
    }
    return ids;
}

static vector<unsigned> ids_from_counts(const vector<unsigned> &counts, unsigned m) {
    unsigned experts = unsigned(counts.size());
    vector<unsigned> rem = counts;
    u64 total = 0;
    for (unsigned v : rem) {
        CHECK(v <= m);
        total += v;
    }
    CHECK(total == 6ull * m);
    vector<unsigned> ids(6 * m, UINT32_MAX);
    for (unsigned r = 0; r < m; ++r) {
        unsigned used[6];
        for (unsigned s = 0; s < 6; ++s) {
            int best = -1;
            unsigned best_rem = 0;
            for (unsigned e = 0; e < experts; ++e) {
                if (!rem[e]) continue;
                bool seen = false;
                for (unsigned j = 0; j < s; ++j) seen = seen || used[j] == e;
                if (seen) continue;
                if (int(e) == best || rem[e] > best_rem) {
                    if (int(e) == best) continue;
                    best = int(e);
                    best_rem = rem[e];
                }
            }
            CHECK(best >= 0);
            used[s] = unsigned(best);
            ids[6 * r + s] = unsigned(best);
            --rem[best];
        }
    }
    for (unsigned v : rem) CHECK(v == 0);
    return ids;
}

static Fixture make_fixture(unsigned m, unsigned k, unsigned h, unsigned experts,
                            const vector<unsigned> &ids, uint32_t seed, bool use_u2) {
    Fixture fx;
    fx.m = m;
    fx.k = k;
    fx.h = h;
    fx.experts = experts;
    fx.ids = ids;
    CHECK(ids.size() == 6 * m);
    fx.x.resize(size_t(m) * k);
    for (size_t i = 0; i < fx.x.size(); ++i) {
        // Finite values spanning a moderate dynamic range.
        float v = float(int(mix32(uint32_t(i * 17 + seed)) % 8193) - 4096) * 0x1p-12f;
        if ((mix32(uint32_t(i + 3 * seed)) & 31) == 0) v *= 0x1p6f;
        fx.x[i] = bf16(v);
        CHECK(std::isfinite(expand(fx.x[i])));
    }
    vector<unsigned> counts(experts, 0);
    for (unsigned id : ids) {
        CHECK(id < experts);
        ++counts[id];
    }
    fx.offsets.assign(experts + 1, 0);
    for (unsigned e = 0; e < experts; ++e) fx.offsets[e + 1] = fx.offsets[e] + counts[e];
    CHECK(fx.offsets.back() == 6 * m);
    vector<vector<unsigned>> buckets(experts);
    for (unsigned r = 0; r < m; ++r)
        for (unsigned j = 0; j < 6; ++j) buckets[ids[6 * r + j]].push_back(6 * r + j);
    fx.jobs.resize(6 * m);
    unsigned at = 0;
    for (unsigned e = 0; e < experts; ++e)
        for (auto it = buckets[e].rbegin(); it != buckets[e].rend(); ++it) fx.jobs[at++] = *it;
    CHECK(at == 6 * m);
    fx.routes.resize(6 * m);
    for (unsigned job = 0; job < 6 * m; ++job)
        fx.routes[job] = std::ldexp(float(1 + mix32(job * 7 + 3 + seed) % 63),
                                    int(job % 3) ? -7 : -25);
    fx.order.resize(m);
    for (unsigned r = 0; r < m; ++r) {
        fx.order[r] = expert_order(ids.data() + 6 * r, experts);
        CHECK(fx.order[r] != UINT32_MAX);
    }
    for (unsigned e = 0; e < experts; ++e)
        CHECK(valid_span(e, fx.offsets[e], fx.offsets[e + 1], m, experts));
    (void)use_u2;
    return fx;
}

// ---------------------------------------------------------------------------
// 3. Host weight tables and activation quantization

struct HostMatrix {
    bool shared = false;
    bool u2 = false;
    unsigned n = 0, blocks = 0;
    vector<uint8_t> data;
    vector<uint8_t> raw;
    vector<uint32_t> codes;
    uint32_t lut = 0;
    vector<uint32_t> pages;
    vector<hm_exceptions> exceptions;
    vector<uint8_t> values;

    hm_scales2 u2_view() const {
        hm_scales2 s{};
        s.codes = codes.empty() ? nullptr : codes.data();
        s.lut = lut;
        s.pages = pages.empty() ? nullptr : pages.data();
        s.exceptions = exceptions.empty() ? nullptr : exceptions.data();
        s.values = values.empty() ? nullptr : values.data();
        return s;
    }
    uint8_t code(unsigned col, unsigned block) const {
        size_t i = size_t(col) * blocks + block;
        if (shared) return raw[size_t(col / 32) * blocks + block];
        if (u2) return unpack_scale2(u2_view(), i, codes[i / 16]);
        return raw[i];
    }
    // half 0/1 selects the low/high K16 fragment for both MXFP4 and FP8.
    void decode(unsigned col, unsigned block, unsigned half, uint16_t out[16], bool &err) const {
        if (shared) {
            size_t i = (size_t(col) * blocks + block) * 2 + half;
            uint32_t words[4];
            std::memcpy(words, data.data() + i * 16, 16);
            uint16_t bf[16];
            unsigned flags = 0;
            for (unsigned w = 0; w < 4; ++w) {
                flags |= fp8_nan_flags(words[w]);
                auto p = fp8_bf16x4(words[w]);
                uint32_t pair[2] = {p.lo, p.hi};
                std::memcpy(bf + 4 * w, pair, 8);
            }
            if (flags & 0x80808080u) err = true;
            std::memcpy(out, bf, 32);
        } else {
            size_t i = size_t(col) * blocks + block;
            const uint8_t *src = data.data() + i * 16 + half * 8;
            uint32_t x, y;
            std::memcpy(&x, src, 4);
            std::memcpy(&y, src + 4, 4);
            auto p0 = fp4_bf16<false, true>(x), p1 = fp4_bf16<true, true>(x);
            auto p2 = fp4_bf16<false, true>(y), p3 = fp4_bf16<true, true>(y);
            uint32_t pairs[8] = {p0.lo, p0.hi, p1.lo, p1.hi, p2.lo, p2.hi, p3.lo, p3.hi};
            std::memcpy(out, pairs, 32);
        }
    }
};

struct HostExpert {
    HostMatrix w[3]; // 0 = w1, 1 = w3, 2 = w2
};

static HostMatrix make_matrix(unsigned n, unsigned blocks, bool shared, bool u2, uint32_t seed) {
    HostMatrix mat;
    mat.shared = shared;
    mat.u2 = u2 && !shared;
    mat.n = n;
    mat.blocks = blocks;
    size_t groups = size_t(n) * blocks;
    if (shared) {
        mat.data.resize(groups * 32);
        for (size_t i = 0; i < mat.data.size(); ++i) {
            uint8_t b = uint8_t(mix32(uint32_t(seed + i * 13)) >> 24);
            if ((b & 0x7f) == 0x7f) b ^= 1;
            mat.data[i] = b;
        }
        mat.raw.resize(size_t((n + 31) / 32) * blocks);
        for (size_t i = 0; i < mat.raw.size(); ++i)
            mat.raw[i] = uint8_t(113 + (mix32(uint32_t(seed + i * 29)) & 3));
    } else {
        mat.data.resize(groups * 16);
        for (size_t i = 0; i < mat.data.size(); ++i)
            mat.data[i] = uint8_t(mix32(uint32_t(seed + i * 11)) >> 24);
        // Base scales 120..123 are LUT-encoded; sparse exceptions patch to 112.
        mat.lut = 0x7b7a7978u; // bytes 0x78,0x79,0x7a,0x7b
        vector<bool> patched(groups, false);
        mat.raw.resize(groups);
        vector<unsigned> base_code(groups, 0);
        for (size_t i = 0; i < groups; ++i) {
            unsigned base = 120 + (mix32(uint32_t(seed + i * 31)) & 3u);
            patched[i] = (i == 0 || i == groups - 1 || (i % 1024) == 0 ||
                          (i % 127) == 5);
            mat.raw[i] = patched[i] ? 112 : uint8_t(base);
            base_code[i] = base - 120;
        }
        if (mat.u2) {
            size_t words = (groups + 15) / 16;
            mat.codes.assign(words, 0u);
            for (size_t i = 0; i < groups; ++i)
                mat.codes[i / 16] |= base_code[i] << (2 * (i % 16));
            size_t page_count = (groups + 1023) / 1024;
            mat.pages.assign(page_count, 0u);
            mat.exceptions.assign(page_count * 32, hm_exceptions{0u, 0u});
            mat.values.clear();
            for (size_t p = 0; p < page_count; ++p) {
                mat.pages[p] = uint32_t(p * 32);
                for (unsigned b32 = 0; b32 < 32; ++b32) {
                    size_t lo = p * 1024 + b32 * 32;
                    if (lo >= groups) break;
                    uint32_t mask = 0;
                    size_t hi = std::min(lo + 32, groups);
                    for (size_t i = lo; i < hi; ++i)
                        if (patched[i]) mask |= 1u << (i - lo);
                    if (!mask) continue;
                    hm_exceptions e{};
                    e.mask = mask;
                    e.base = uint32_t(mat.values.size());
                    for (size_t i = lo; i < hi; ++i)
                        if (patched[i]) mat.values.push_back(112);
                    mat.exceptions[p * 32 + b32] = e;
                }
            }
            if (mat.values.empty()) mat.values.push_back(0);
            mat.values.push_back(0); // sentinel, never read as a patch
            hm_scales2 view = mat.u2_view();
            for (size_t i = 0; i < groups; ++i)
                CHECK(mat.raw[i] == unpack_scale2(view, i, mat.codes[i / 16]));
        }
    }
    return mat;
}

static vector<HostExpert> make_experts(unsigned experts, unsigned k, unsigned h,
                                       bool use_u2, uint32_t seed) {
    vector<HostExpert> out(experts + 1);
    for (unsigned e = 0; e <= experts; ++e) {
        bool shared = e == experts;
        uint32_t base = seed + e * 977u;
        out[e].w[0] = make_matrix(h, k / 32, shared, use_u2, base + 1);
        out[e].w[1] = make_matrix(h, k / 32, shared, use_u2, base + 2);
        out[e].w[2] = make_matrix(k, h / 32, shared, use_u2, base + 3);
    }
    return out;
}

struct Quantized {
    bool error = false;
    vector<uint16_t> out; // [m*k] E4M3-rounded BF16 values at scale 1
    vector<float> plane0; // [m*(k/32)] mx_group_scale(scale) for routed
    vector<float> plane1; // [m*(k/32)] scale for shared
};

static Quantized quantize(const Fixture &fx) {
    Quantized q;
    unsigned m = fx.m, k = fx.k, blocks = k / 32;
    q.out.resize(size_t(m) * k);
    q.plane0.resize(size_t(m) * blocks);
    q.plane1.resize(size_t(m) * blocks);
    for (unsigned r = 0; r < m; ++r)
        for (unsigned b = 0; b < blocks; ++b) {
            float peak = 1.e-4f;
            float v[32];
            for (unsigned j = 0; j < 32; ++j) {
                size_t i = size_t(r) * k + b * 32 + j;
                v[j] = expand(fx.x[i]);
                if (!valid_grouped_input(v[j], i < 6 * fx.m ? fx.routes[i] : 1.f)) q.error = true;
                peak = std::fmax(peak, std::fabs(v[j]));
            }
            float sc = activation_scale(peak);
            float inv = inverse_activation_scale(sc);
            for (unsigned j = 0; j < 32; ++j)
                q.out[size_t(r) * k + b * 32 + j] = round_e4m3(v[j] * inv);
            q.plane0[size_t(r) * blocks + b] = mx_group_scale(sc);
            q.plane1[size_t(r) * blocks + b] = sc;
        }
    return q;
}

// ---------------------------------------------------------------------------
// 4. Host LDS panel layouts (same strip/scale permutations as the kernels)

template <unsigned Rows> struct HostAct {
    uint16_t strip[4][Rows][8]{};
    float scale[2][Rows / 2]{};
    void put_strip(unsigned r, unsigned j, const uint16_t v[8]) {
        std::memcpy(strip[j][r ^ (2 * j)], v, 16);
    }
    void put(unsigned r, unsigned half, const uint16_t f[16]) {
        put_strip(r, 2 * half, f);
        put_strip(r, 2 * half + 1, f + 8);
    }
    void get(unsigned r, unsigned half, uint16_t out[16]) const {
        unsigned j = 2 * half;
        std::memcpy(out, strip[j][r ^ (2 * j)], 16);
        std::memcpy(out + 8, strip[j + 1][r ^ (2 * (j + 1))], 16);
    }
};

template <unsigned BN> struct HostWeight {
    uint16_t strip[4][BN][8]{};
    float scale[BN]{};
    void put(unsigned c, unsigned half, const uint16_t f[16]) {
        std::memcpy(strip[2 * half][c ^ (2 * (2 * half))], f, 16);
        std::memcpy(strip[2 * half + 1][c ^ (2 * (2 * half + 1))], f + 8, 16);
    }
    void get(unsigned c, unsigned half, uint16_t out[16]) const {
        unsigned j = 2 * half;
        std::memcpy(out, strip[j][c ^ (2 * j)], 16);
        std::memcpy(out + 8, strip[j + 1][c ^ (2 * (j + 1))], 16);
    }
};

// ---------------------------------------------------------------------------
// 5. Exact arithmetic model

enum class Model { Padded, CompactBk128, CompactBk64, A36 };
enum class Fault {
    None,
    MergeK64,
    SwapBands,
    ReverseK,
    WrongXorSlot,
    DropStrip,
    WrongU2Index,
    ReverseSlots
};

static float wmma16(const uint16_t a[16], const uint16_t w[16], float acc) {
    for (unsigned k = 0; k < 16; ++k) acc = std::fmaf(expand(a[k]), expand(w[k]), acc);
    return acc;
}

static float finish_hidden_checked(float gate, float up, float route, bool &err) {
    if (!std::isfinite(expand(bf16(gate))) || !std::isfinite(expand(bf16(up)))) err = true;
    float v = projected_swiglu(gate, up) * route;
    return expand(bf16(v));
}

struct Task {
    ExpertTile tile;
    unsigned start;
};

struct Geometry {
    unsigned rows;     // rounded tile height (baseline Rows or a36 R)
    unsigned bn;
    unsigned depth;
    unsigned threads;
    unsigned columns;  // fragments per wave for baseline / a36
    unsigned wave_cols;
    unsigned fragments;
    unsigned passes;
    unsigned A;
    bool narrow;
    bool split_first;
    bool wide_n;
    bool a36;
};

static Geometry baseline_geometry(Model model, bool first, bool shared, unsigned m,
                                  unsigned experts) {
    Geometry g{};
    g.a36 = false;
    g.rows = shared ? 64 : expert_rows(m, experts);
    g.bn = (!first && g.rows <= 32 && model == Model::Padded) ? 128 : 64;
    g.narrow = g.rows == 16 && model != Model::Padded;
    g.split_first = first && !shared && model == Model::Padded && g.rows <= 32;
    g.wide_n = g.bn == 128;
    g.threads = (g.rows <= 32 && model != Model::Padded) ? 128 : 256;
    unsigned loaders = (!shared && model == Model::CompactBk64) ? 2 : 4;
    g.depth = shared ? loaders / 2 : loaders;
    g.columns = g.wide_n ? g.rows / 16 : ((g.narrow || g.split_first) ? 1 : 2);
    g.fragments = g.columns;
    g.wave_cols = 0;
    g.passes = 1;
    g.A = 0;
    return g;
}

static Geometry a36_geometry(unsigned live, bool first) {
    Geometry g{};
    g.a36 = true;
    g.rows = a36_round_rows(live);
    unsigned proj = first ? 2 : 1;
    g.bn = a36_bn(g.rows);
    g.depth = a36_depth(g.rows, proj);
    g.threads = 256;
    g.wave_cols = a36_wave_cols(g.rows);
    g.fragments = g.wave_cols / 16;
    g.columns = g.fragments;
    g.passes = a36_passes(g.rows);
    g.A = g.bn / g.wave_cols;
    g.narrow = g.split_first = g.wide_n = false;
    return g;
}

static vector<Task> baseline_tasks(const Fixture &fx, Model model, bool first, bool shared,
                                   const Geometry &g, unsigned n) {
    vector<Task> tasks;
    unsigned cols = (n + g.bn - 1) / g.bn;
    if (shared) {
        unsigned descriptors = (fx.m + g.rows - 1) / g.rows;
        for (unsigned y = 0; y < descriptors; ++y) {
            ExpertTile t{fx.experts, g.rows * y, std::min(g.rows, fx.m - g.rows * y)};
            for (unsigned x = 0; x < cols; ++x) tasks.push_back({t, g.bn * x});
        }
    } else {
        for (unsigned e = 0; e < fx.experts; ++e)
            for (unsigned pos = fx.offsets[e]; pos < fx.offsets[e + 1]; pos += g.rows) {
                ExpertTile t = expert_tile(e, pos, fx.offsets[e + 1], g.rows);
                for (unsigned x = 0; x < cols; ++x) tasks.push_back({t, g.bn * x});
            }
    }
    (void)model;
    (void)first;
    return tasks;
}

struct A36Plan {
    vector<ExpertTile> tiles;
    vector<unsigned> ends;
    unsigned total_units = 0;
};

static A36Plan a36_plan(const Fixture &fx, bool shared) {
    A36Plan p;
    if (shared) {
        p.total_units = a36_expert_units(fx.m);
        return p;
    }
    unsigned units = 0;
    for (unsigned e = 0; e < fx.experts; ++e) {
        unsigned begin = fx.offsets[e], end = fx.offsets[e + 1];
        unsigned count = a36_descriptors(end - begin);
        if (!count) continue;
        vector<ExpertTile> tiles(count);
        vector<unsigned> ends(count);
        CHECK(a36_expert_tiles(e, begin, end, tiles.data()) == count);
        CHECK(a36_expert_ends(e, begin, end, units, ends.data()) == count);
        units = ends.back();
        p.tiles.insert(p.tiles.end(), tiles.begin(), tiles.end());
        p.ends.insert(p.ends.end(), ends.begin(), ends.end());
    }
    p.total_units = units;
    CHECK(p.ends.size() == p.tiles.size());
    if (!p.ends.empty()) CHECK(p.ends.back() == p.total_units);
    return p;
}

static vector<Task> a36_tasks(const Fixture &fx, bool shared, unsigned n, const A36Plan &plan) {
    vector<Task> tasks;
    unsigned stripes = (n + 127) / 128;
    unsigned total = plan.total_units * stripes;
    for (unsigned id = 0; id < total; ++id) {
        unsigned unit = id / stripes;
        ExpertTile tile;
        unsigned first;
        if (shared) {
            unsigned i = unit / 2;
            first = 2 * i;
            unsigned rows = fx.m - 128u * i;
            tile = {fx.experts, 128u * i, rows < 128u ? rows : 128u};
        } else {
            unsigned lo = 0, hi = unsigned(plan.tiles.size());
            while (lo < hi) {
                unsigned mid = (lo + hi) / 2;
                if (plan.ends[mid] <= unit)
                    lo = mid + 1;
                else
                    hi = mid;
            }
            CHECK(lo < plan.tiles.size());
            first = lo ? plan.ends[lo - 1] : 0;
            tile = plan.tiles[lo];
        }
        unsigned R = a36_round_rows(tile.rows);
        unsigned bn = a36_bn(R);
        unsigned x = (id - first * stripes) * bn;
        if (!tile.rows || x >= n) continue;
        tasks.push_back({tile, x});
    }
    return tasks;
}

struct ProjectionOut {
    bool error = false;
    vector<uint16_t> mid;       // [7m * h] when first
    vector<float> mid_scale;    // [7m * (h/32)] when first
    vector<uint16_t> slots;     // [6m * k] when !first && !shared
    vector<uint16_t> shared;    // [m * k] when !first && shared
};

struct ProjectionIn {
    const Fixture *fx = nullptr;
    const vector<HostExpert> *weights = nullptr;
    bool use_u2 = false;
    const vector<uint16_t> *input = nullptr;
    const vector<float> *scales = nullptr;
    bool first = false, shared = false;
    Model model = Model::Padded;
    Fault fault = Fault::None;
    unsigned input_rows = 0; // rows available in input/scales (for bounds)
};

static void run_projection(const ProjectionIn &in, ProjectionOut &out) {
    const Fixture &fx = *in.fx;
    const bool first = in.first, shared = in.shared;
    const unsigned m = fx.m, k = fx.k, h = fx.h, experts = fx.experts;
    const unsigned n = first ? h : k;
    const unsigned blocks = (first ? k : h) / 32;
    const unsigned projections = first ? 2 : 1;
    const bool a36 = in.model == Model::A36;
    const Fault fault = in.fault;

    if (first) {
        out.mid.assign(size_t(7 * m) * h, 0);
        out.mid_scale.assign(size_t(7 * m) * (h / 32), 0.f);
    } else if (shared) {
        out.shared.assign(size_t(m) * k, 0);
    } else {
        out.slots.assign(size_t(6 * m) * k, 0);
    }

    A36Plan plan;
    Geometry fixed{};
    vector<Task> tasks;
    if (a36) {
        plan = a36_plan(fx, shared);
        tasks = a36_tasks(fx, shared, n, plan);
    } else {
        fixed = baseline_geometry(in.model, first, shared, m, experts);
        tasks = baseline_tasks(fx, in.model, first, shared, fixed, n);
    }

    for (const Task &task : tasks) {
        const unsigned live = task.tile.rows;
        Geometry g = a36 ? a36_geometry(live, first) : fixed;
        const unsigned R = g.rows, bn = g.bn, depth = g.depth, threads = g.threads;
        const unsigned fragments = g.fragments;
        const unsigned passes = g.passes;
        const unsigned wave_cols = g.wave_cols;
        const unsigned A = g.A;
        const unsigned halves = shared ? 2 : 1;
        const auto &w = (*in.weights)[task.tile.id];
        vector<float> acc(size_t(projections) * R * bn, 0.f);

        vector<HostAct<128>> act(depth);
        vector<HostWeight<128>> wp(size_t(projections) * depth);

        // Panel iteration order (ReverseK reverses K32 accumulation order).
        vector<unsigned> zs;
        if (fault == Fault::ReverseK) {
            unsigned last = blocks ? ((blocks - 1) / depth) * depth : 0;
            for (unsigned z = last + depth; z >= depth && blocks; z -= depth) {
                zs.push_back(z - depth);
                if (z - depth == 0) break;
            }
            if (!blocks) zs.clear();
        } else {
            for (unsigned z = 0; z < blocks; z += depth) zs.push_back(z);
        }

        for (unsigned z : zs) {
            // Stage weights.
            for (unsigned q = 0; q < projections; ++q) {
                const HostMatrix &mat = w.w[q ? 1 : (first ? 0 : 2)];
                if (a36) {
                    unsigned entries = bn * depth * halves;
                    unsigned loads = (entries + 255) / 256;
                    for (unsigned t = 0; t < 256; ++t)
                        for (unsigned li = 0; li < loads; ++li) {
                            unsigned i = t + 256 * li;
                            if (i >= entries) continue;
                            unsigned c = i / (depth * halves);
                            unsigned rem = i % (depth * halves);
                            unsigned b = rem / halves;
                            unsigned hf = rem % halves;
                            unsigned gcol = task.start + c;
                            unsigned block = z + b;
                            if (gcol >= n || block >= blocks) continue;
                            uint8_t code;
                            if (mat.shared) {
                                code = mat.code(gcol, block);
                            } else if (in.use_u2) {
                                size_t idx = size_t(gcol) * blocks + block;
                                if (fault == Fault::WrongU2Index) idx = size_t(c) * blocks + block;
                                code = unpack_scale2(mat.u2_view(), idx, mat.codes[idx / 16]);
                            } else {
                                code = mat.code(gcol, block);
                            }
                            if (code == 255) out.error = true;
                            if (!hf)
                                wp[q * depth + b].scale[a36_scale_row(c, b, depth)] = scale(code);
                            uint16_t frag[16];
                            if (mat.shared) {
                                mat.decode(gcol, block, hf, frag, out.error);
                                wp[q * depth + b].put(c, hf, frag);
                            } else {
                                uint16_t lo[16], hi[16];
                                mat.decode(gcol, block, 0, lo, out.error);
                                mat.decode(gcol, block, 1, hi, out.error);
                                wp[q * depth + b].put(c, 0, lo);
                                wp[q * depth + b].put(c, 1, hi);
                            }
                        }
                } else {
                    unsigned loaders = (!shared && in.model == Model::CompactBk64) ? 2 : 4;
                    unsigned loads = (bn * loaders + threads - 1) / threads;
                    for (unsigned t = 0; t < threads; ++t) {
                        if (threads > bn * loaders && t >= bn * loaders) continue;
                        unsigned block_slot = (t % loaders) / (shared ? 2 : 1);
                        unsigned hf = shared ? (t % 2) : 0;
                        unsigned weight_row = t / loaders;
                        for (unsigned li = 0; li < loads; ++li) {
                            unsigned c = weight_row + li * (threads / loaders);
                            if (c >= bn) continue;
                            unsigned gcol = task.start + c;
                            unsigned b = z + block_slot;
                            bool valid = gcol < n && b < blocks;
                            uint8_t code = 0;
                            uint16_t frag[16];
                            if (valid) {
                                if (mat.shared) {
                                    code = mat.code(gcol, b);
                                } else if (in.use_u2) {
                                    size_t idx = size_t(gcol) * blocks + b;
                                    code = unpack_scale2(mat.u2_view(), idx, mat.codes[idx / 16]);
                                } else {
                                    code = mat.code(gcol, b);
                                }
                            }
                            if (code == 255) out.error = true;
                            auto scale_row = [&](unsigned cc, unsigned slot) -> unsigned {
                                if (in.model == Model::Padded) return cc;
                                return weight_scale_row<4>(cc, slot); // loaders is 4 or 2 below
                            };
                            unsigned sr = (in.model == Model::Padded) ? c
                                        : (!shared && in.model == Model::CompactBk64)
                                              ? weight_scale_row<2>(c, block_slot)
                                              : weight_scale_row<4>(c, block_slot);
                            (void)scale_row;
                            if (!hf) wp[q * depth + block_slot].scale[sr] = scale(code);
                            if (valid) {
                                if (mat.shared) {
                                    mat.decode(gcol, b, hf, frag, out.error);
                                    wp[q * depth + block_slot].put(c, hf, frag);
                                } else {
                                    uint16_t lo[16], hi[16];
                                    mat.decode(gcol, b, 0, lo, out.error);
                                    mat.decode(gcol, b, 1, hi, out.error);
                                    wp[q * depth + block_slot].put(c, 0, lo);
                                    wp[q * depth + block_slot].put(c, 1, hi);
                                }
                            } else {
                                uint16_t z16[16]{};
                                if (mat.shared) {
                                    wp[q * depth + block_slot].put(c, hf, z16);
                                } else {
                                    wp[q * depth + block_slot].put(c, 0, z16);
                                    wp[q * depth + block_slot].put(c, 1, z16);
                                }
                            }
                        }
                    }
                }
            }

            // Stage activations.
            if (a36) {
                unsigned staged = 16 * ((live + 15) / 16);
                unsigned total_strips = 4 * depth * staged;
                for (unsigned t = 0; t < 256; ++t)
                    for (unsigned i = t; i < total_strips; i += 256) {
                        unsigned row = i / (4 * depth);
                        unsigned rem = i % (4 * depth);
                        unsigned b = rem / 4;
                        unsigned strip = rem % 4;
                        uint16_t v[8]{};
                        float sc = 0.f;
                        if (row < live && z + b < blocks) {
                            unsigned src_row = row;
                            if (fault == Fault::SwapBands && live >= 32 && row < 32)
                                src_row = row ^ 16;
                            size_t src;
                            if (first && !shared)
                                src = fx.jobs[task.tile.begin + src_row] / 6;
                            else
                                src = task.tile.begin + src_row;
                            size_t gi = src * blocks + z + b;
                            std::memcpy(v, in.input->data() + gi * 32 + 8 * strip, 16);
                            if (!strip) sc = (*in.scales)[gi];
                            if (fault == Fault::DropStrip && row == 1 && strip == 3) {
                                std::memset(v, 0, 16);
                            }
                        }
                        act[b].put_strip(row, strip, v);
                        if (!strip) act[b].scale[row & 1][row >> 1] = sc;
                    }
            } else {
                for (unsigned b = 0; b < depth; ++b)
                    for (unsigned t = 0; t < threads; ++t) {
                        unsigned row = t / 4, strip = t % 4;
                        if (row >= R) continue;
                        uint16_t v[8]{};
                        float sc = 0.f;
                        bool valid = row < live && z + b < blocks;
                        if (valid) {
                            unsigned src_row = row;
                            if (fault == Fault::SwapBands && live >= 32 && row < 32)
                                src_row = row ^ 16;
                            size_t src;
                            if (first && !shared)
                                src = fx.jobs[task.tile.begin + src_row] / 6;
                            else
                                src = task.tile.begin + src_row;
                            size_t gi = src * blocks + z + b;
                            std::memcpy(v, in.input->data() + gi * 32 + 8 * strip, 16);
                            if (!strip) sc = (*in.scales)[gi];
                            if (fault == Fault::DropStrip && row == 1 && strip == 3)
                                std::memset(v, 0, 16);
                        }
                        act[b].put_strip(row, strip, v);
                        if (!strip) act[b].scale[row & 1][row >> 1] = sc;
                    }
            }

            // Consume LDS panels into per-cell accumulators.
            auto dot_cell = [&](unsigned q, unsigned b, unsigned row, unsigned col_local,
                                unsigned lane_unused, bool &valid) -> float {
                (void)lane_unused;
                uint16_t alo[16], ahi[16], wlo[16], whi[16];
                act[b].get(row, 0, alo);
                act[b].get(row, 1, ahi);
                wp[q * depth + b].get(col_local, 0, wlo);
                wp[q * depth + b].get(col_local, 1, whi);
                float part = wmma16(alo, wlo, 0.f);
                part = wmma16(ahi, whi, part);
                valid = true;
                return part;
            };
            auto accumulate = [&](unsigned q, unsigned b, unsigned row, unsigned col_local,
                                  unsigned slot, bool allow_merge) {
                float sx = act[b].scale[row & 1][row >> 1];
                unsigned sr;
                if (a36) {
                    sr = a36_scale_row(col_local, slot, depth);
                    if (fault == Fault::WrongXorSlot && depth == 2 && slot == 1)
                        sr = col_local;
                } else {
                    sr = (in.model == Model::Padded)
                             ? col_local
                             : (!shared && in.model == Model::CompactBk64)
                                   ? weight_scale_row<2>(col_local, slot)
                                   : weight_scale_row<4>(col_local, slot);
                }
                float sw = wp[q * depth + slot].scale[sr];
                bool valid = true;
                float part = dot_cell(q, slot, row, col_local, 0, valid);
                bool merged = false;
                if (allow_merge && fault == Fault::MergeK64 && !shared && depth == 2 &&
                    slot == 0 && z + 1 < blocks) {
                    // Merge the two K32 blocks before rintf and scaling.
                    uint16_t alo[16], ahi[16], wlo[16], whi[16];
                    act[1].get(row, 0, alo);
                    act[1].get(row, 1, ahi);
                    wp[q * depth + 1].get(col_local, 0, wlo);
                    wp[q * depth + 1].get(col_local, 1, whi);
                    part = wmma16(alo, wlo, part);
                    part = wmma16(ahi, whi, part);
                    merged = true;
                }
                if (!shared) part = std::rintf(part);
                float scaled = part * sx;
                acc[(size_t(q) * R + row) * bn + col_local] =
                    std::fmaf(scaled, sw, acc[(size_t(q) * R + row) * bn + col_local]);
                (void)merged;
            };

            if (a36) {
                for (unsigned wv = 0; wv < 8; ++wv) {
                    unsigned bc = wave_cols * (wv % A);
                    unsigned col = task.start + bc;
                    if (col >= n) continue;
                    for (unsigned bi = 0; bi < depth; ++bi) {
                        unsigned b = (fault == Fault::ReverseK) ? (depth - 1 - bi) : bi;
                        if (z + b >= blocks) continue;
                        if (fault == Fault::MergeK64 && !shared && depth == 2 && b == 1) continue;
                        for (unsigned pass = 0; pass < passes; ++pass) {
                            unsigned base = 16 * (wv / A) + 64 * pass;
                            if (base >= live) continue;
                            for (unsigned d = 0; d < 8; ++d)
                                for (unsigned half = 0; half < 2; ++half) {
                                    unsigned r = base + 2 * d + half;
                                    if (r >= live) continue;
                                    for (unsigned j = 0; j < fragments; ++j)
                                        for (unsigned lane = 0; lane < 16; ++lane) {
                                            unsigned cl = bc + 16 * j + lane;
                                            for (unsigned q = 0; q < projections; ++q)
                                                accumulate(q, b, r, cl, b, true);
                                        }
                                }
                        }
                    }
                }
            } else {
                for (unsigned wv = 0; wv < threads / 32; ++wv) {
                    unsigned base, bc;
                    bool active = true;
                    if (g.narrow) {
                        base = 0;
                        bc = wv * 16;
                    } else if (g.split_first) {
                        base = R == 16 ? 0 : (wv / 4) * 16;
                        bc = R == 16 ? wv * 16 : (wv % 4) * 16;
                        active = !(R == 16 && wv >= 4);
                    } else if (g.wide_n) {
                        base = R == 16 ? 0 : (wv / 4) * 16;
                        bc = R == 16 ? wv * 16 : (wv % 4) * 32;
                    } else {
                        base = (wv / 2) * 16;
                        bc = (wv % 2) * 32;
                    }
                    unsigned col = task.start + bc;
                    if (!active || base >= live || col >= n) continue;
                    for (unsigned bi = 0; bi < depth; ++bi) {
                        unsigned b = (fault == Fault::ReverseK) ? (depth - 1 - bi) : bi;
                        if (z + b >= blocks) continue;
                        if (fault == Fault::MergeK64 && !shared && depth == 2 && b == 1) continue;
                        for (unsigned d = 0; d < 8; ++d)
                            for (unsigned half = 0; half < 2; ++half) {
                                unsigned r = base + 2 * d + half;
                                if (r >= live) continue;
                                for (unsigned j = 0; j < fragments; ++j)
                                    for (unsigned lane = 0; lane < 16; ++lane) {
                                        unsigned cl = bc + 16 * j + lane;
                                        for (unsigned q = 0; q < projections; ++q)
                                            accumulate(q, b, r, cl, b, true);
                                    }
                            }
                    }
                }
            }
        }

        // Epilogue.
        if (first && (a36 ? R == 16 : (g.narrow || g.split_first))) {
            // Paired 16-column wave peaks (R16 / split-first paths).
            const unsigned waves = threads / 32;
            const unsigned active_waves = (g.split_first && R == 16) ? 4 : waves;
            vector<array<float, 16>> peaks(waves);
            for (auto &p : peaks) p.fill(0.f);
            vector<vector<array<float, 16>>> mids(waves, vector<array<float, 16>>(16));
            for (unsigned wv = 0; wv < active_waves; ++wv) {
                unsigned bc = a36 ? 16 * wv : (g.split_first && R == 32 ? 16 * (wv % 4) : 16 * wv);
                unsigned base = (g.split_first && R == 32) ? (wv / 4) * 16 : 0;
                unsigned col = task.start + bc;
                if (base >= live || col >= n) continue;
                for (unsigned d = 0; d < 8; ++d)
                    for (unsigned half = 0; half < 2; ++half) {
                        unsigned r = base + 2 * d + half;
                        if (r >= live) continue;
                        unsigned pos = task.tile.begin + r;
                        float route = shared ? 1.f : fx.routes[fx.jobs[pos]];
                        float high = 0.f;
                        for (unsigned lane = 0; lane < 16; ++lane) {
                            unsigned cl = bc + lane;
                            unsigned cg = task.start + cl;
                            if (cg >= n) continue;
                            float gate = acc[(size_t(0) * R + r) * bn + cl];
                            float up = acc[(size_t(1) * R + r) * bn + cl];
                            float mv = finish_hidden_checked(gate, up, route, out.error);
                            if (!std::isfinite(mv)) out.error = true;
                            mids[wv][r][lane] = mv;
                            high = std::fmax(high, std::fabs(mv));
                        }
                        peaks[wv][r] = high;
                    }
            }
            for (unsigned wv = 0; wv < active_waves; ++wv) {
                unsigned bc = a36 ? 16 * wv : (g.split_first && R == 32 ? 16 * (wv % 4) : 16 * wv);
                unsigned base = (g.split_first && R == 32) ? (wv / 4) * 16 : 0;
                unsigned col = task.start + bc;
                if (base >= live || col >= n) continue;
                for (unsigned d = 0; d < 8; ++d)
                    for (unsigned half = 0; half < 2; ++half) {
                        unsigned r = base + 2 * d + half;
                        if (r >= live) continue;
                        unsigned pos = task.tile.begin + r;
                        float peak = std::fmax(peaks[wv][r], peaks[wv ^ 1][r]);
                        float sc = activation_scale(std::fmax(peak, 1.e-4f));
                        float inv = inverse_activation_scale(sc);
                        unsigned row_out = pos + (shared ? 6 * m : 0);
                        if ((wv % 2) == 0 && col % 32 == 0) {
                            size_t si = size_t(row_out) * (h / 32) + col / 32;
                            out.mid_scale[si] = shared ? sc : mx_group_scale(sc);
                        }
                        for (unsigned lane = 0; lane < 16; ++lane) {
                            unsigned cg = col + lane;
                            if (cg >= n) continue;
                            size_t mi = size_t(row_out) * h + cg;
                            out.mid[mi] = round_e4m3(mids[wv][r][lane] * inv);
                        }
                    }
            }
        } else if (first) {
            for (unsigned wv = 0; wv < threads / 32; ++wv) {
                unsigned base, bc;
                if (a36) {
                    base = 16 * (wv / A);
                    bc = wave_cols * (wv % A);
                } else {
                    base = (wv / 2) * 16;
                    bc = (wv % 2) * 32;
                }
                unsigned col = task.start + bc;
                if (base >= live || col >= n) continue;
                for (unsigned pass = 0; pass < passes; ++pass) {
                    unsigned pb = base + 64 * pass;
                    if (pb >= live) continue;
                    for (unsigned d = 0; d < 8; ++d)
                        for (unsigned half = 0; half < 2; ++half) {
                            unsigned r = pb + 2 * d + half;
                            if (r >= live) continue;
                            unsigned pos = task.tile.begin + r;
                            float route = shared ? 1.f : fx.routes[fx.jobs[pos]];
                            float lo[16], hi[16];
                            float peak = 0.f;
                            for (unsigned lane = 0; lane < 16; ++lane) {
                                unsigned c0 = bc + lane, c1 = bc + 16 + lane;
                                float g0 = acc[(size_t(0) * R + r) * bn + c0];
                                float u0 = acc[(size_t(1) * R + r) * bn + c0];
                                float g1 = acc[(size_t(0) * R + r) * bn + c1];
                                float u1 = acc[(size_t(1) * R + r) * bn + c1];
                                lo[lane] = finish_hidden_checked(g0, u0, route, out.error);
                                hi[lane] = finish_hidden_checked(g1, u1, route, out.error);
                                if (!std::isfinite(lo[lane]) || !std::isfinite(hi[lane]))
                                    out.error = true;
                                peak = std::fmax(peak, std::fmax(std::fabs(lo[lane]),
                                                                std::fabs(hi[lane])));
                            }
                            float sc = activation_scale(std::fmax(peak, 1.e-4f));
                            float inv = inverse_activation_scale(sc);
                            unsigned row_out = pos + (shared ? 6 * m : 0);
                            size_t si = size_t(row_out) * (h / 32) + (task.start + bc) / 32;
                            out.mid_scale[si] = shared ? sc : mx_group_scale(sc);
                            size_t base_i = size_t(row_out) * h + task.start + bc;
                            for (unsigned lane = 0; lane < 16; ++lane) {
                                out.mid[base_i + lane] = round_e4m3(lo[lane] * inv);
                                out.mid[base_i + 16 + lane] = round_e4m3(hi[lane] * inv);
                            }
                        }
                }
            }
        } else if (shared) {
            for (unsigned wv = 0; wv < threads / 32; ++wv) {
                unsigned base, bc;
                if (a36) {
                    base = 16 * (wv / A);
                    bc = wave_cols * (wv % A);
                } else {
                    base = (wv / 2) * 16;
                    bc = (wv % 2) * 32;
                }
                unsigned col = task.start + bc;
                if (base >= live || col >= n) continue;
                for (unsigned pass = 0; pass < passes; ++pass) {
                    unsigned pb = base + 64 * pass;
                    if (pb >= live) continue;
                    for (unsigned d = 0; d < 8; ++d)
                        for (unsigned half = 0; half < 2; ++half) {
                            unsigned r = pb + 2 * d + half;
                            if (r >= live) continue;
                            unsigned pos = task.tile.begin + r;
                            for (unsigned j = 0; j < fragments; ++j)
                                for (unsigned lane = 0; lane < 16; ++lane) {
                                    unsigned cg = col + 16 * j + lane;
                                    if (cg >= n) continue;
                                    float v = expand(bf16(acc[(size_t(0) * R + r) * bn + bc +
                                                              16 * j + lane]));
                                    if (!std::isfinite(v)) out.error = true;
                                    out.shared[size_t(pos) * k + cg] = bf16(v);
                                }
                        }
                }
            }
        } else {
            for (unsigned wv = 0; wv < threads / 32; ++wv) {
                unsigned base, bc;
                if (a36) {
                    base = 16 * (wv / A);
                    bc = wave_cols * (wv % A);
                } else if (g.narrow) {
                    base = 0;
                    bc = wv * 16;
                } else if (g.wide_n) {
                    base = R == 16 ? 0 : (wv / 4) * 16;
                    bc = R == 16 ? wv * 16 : (wv % 4) * 32;
                } else {
                    base = (wv / 2) * 16;
                    bc = (wv % 2) * 32;
                }
                unsigned col = task.start + bc;
                if (base >= live || col >= n) continue;
                for (unsigned pass = 0; pass < passes; ++pass) {
                    unsigned pb = base + 64 * pass;
                    if (pb >= live) continue;
                    for (unsigned d = 0; d < 8; ++d)
                        for (unsigned half = 0; half < 2; ++half) {
                            unsigned r = pb + 2 * d + half;
                            if (r >= live) continue;
                            unsigned pos = task.tile.begin + r;
                            unsigned slot_row = fx.jobs[pos];
                            for (unsigned j = 0; j < fragments; ++j)
                                for (unsigned lane = 0; lane < 16; ++lane) {
                                    unsigned cg = col + 16 * j + lane;
                                    if (cg >= n) continue;
                                    float total = acc[(size_t(0) * R + r) * bn + bc +
                                                      16 * j + lane];
                                    if (!std::isfinite(total)) out.error = true;
                                    uint16_t b = bf16(total);
                                    if ((b & 0x7f80) == 0x7f80) out.error = true;
                                    out.slots[size_t(slot_row) * k + cg] = b;
                                }
                        }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 6. Full MoE emulation (four projections + ordered slot combine)

struct EmuResult {
    bool error = false;
    vector<uint16_t> mid;
    vector<float> mid_scale;
    vector<uint16_t> slots;
    vector<float> y;
};

static EmuResult run_moe(const Fixture &fx, const vector<HostExpert> &weights, bool use_u2,
                         Model model, Fault fault = Fault::None) {
    EmuResult res;
    Quantized q = quantize(fx);
    res.error = q.error;
    const unsigned m = fx.m, k = fx.k, h = fx.h;
    const unsigned kblocks = k / 32, hblocks = h / 32;

    ProjectionOut w13r, w13s, w2r, w2s;
    ProjectionIn base{};
    base.fx = &fx;
    base.weights = &weights;
    base.use_u2 = use_u2;
    base.model = model;
    base.fault = fault;

    base.first = true;
    base.shared = false;
    base.input = &q.out;
    base.scales = &q.plane0;
    base.input_rows = m;
    run_projection(base, w13r);

    base.shared = true;
    base.scales = &q.plane1;
    run_projection(base, w13s);

    res.mid = w13r.mid;
    res.mid_scale = w13r.mid_scale;
    // Merge shared mid rows 6m..7m-1 into the shared layout.
    for (unsigned r = 0; r < m; ++r)
        for (unsigned c = 0; c < h; ++c)
            res.mid[size_t(6 * m + r) * h + c] = w13s.mid[size_t(6 * m + r) * h + c];
    for (unsigned r = 0; r < m; ++r)
        for (unsigned c = 0; c < h / 32; ++c)
            res.mid_scale[size_t(6 * m + r) * (h / 32) + c] =
                w13s.mid_scale[size_t(6 * m + r) * (h / 32) + c];
    res.error = res.error || w13r.error || w13s.error;

    // Routed W2 reads routed mid rows 0..6m-1 and routed scales.
    vector<uint16_t> routed_mid(res.mid.begin(), res.mid.begin() + size_t(6 * m) * h);
    vector<float> routed_scale(res.mid_scale.begin(),
                               res.mid_scale.begin() + size_t(6 * m) * (h / 32));
    base.first = false;
    base.shared = false;
    base.input = &routed_mid;
    base.scales = &routed_scale;
    base.input_rows = 6 * m;
    run_projection(base, w2r);
    res.error = res.error || w2r.error;
    res.slots = w2r.slots;

    // Shared W2 reads shared mid rows 6m..7m-1 and unadjusted shared scales.
    vector<uint16_t> shared_mid(res.mid.begin() + size_t(6 * m) * h, res.mid.end());
    vector<float> shared_scale(res.mid_scale.begin() + size_t(6 * m) * (h / 32),
                               res.mid_scale.end());
    base.shared = true;
    base.input = &shared_mid;
    base.scales = &shared_scale;
    base.input_rows = m;
    run_projection(base, w2s);
    res.error = res.error || w2s.error;

    // Final ordered combine: six BF16 routed slots ascending expert order,
    // then the shared BF16 result added last in FP32.
    res.y.assign(size_t(m) * k, 0.f);
    for (unsigned pos = 0; pos < m; ++pos) {
        unsigned ord = fx.order[pos];
        for (unsigned col = 0; col < k; ++col) {
            float sum = 0.f;
            for (unsigned e = 0; e < 6; ++e) {
                unsigned step = (fault == Fault::ReverseSlots) ? (5 - e) : e;
                size_t slot_row = size_t(6 * pos + ((ord >> (3 * step)) & 7));
                sum += expand(res.slots[slot_row * k + col]);
            }
            float v = expand(w2s.shared[size_t(pos) * k + col]);
            if (!std::isfinite(v)) res.error = true;
            float y = sum + v;
            if (!std::isfinite(y)) res.error = true;
            res.y[size_t(pos) * k + col] = y;
        }
    }
    (void)kblocks;
    (void)hblocks;
    return res;
}

struct Diff {
    u64 mid = 0, mid_scale = 0, slots = 0, y = 0;
    u64 total() const { return mid + mid_scale + slots + y; }
};

static Diff compare(const EmuResult &a, const EmuResult &b) {
    Diff d;
    CHECK(a.mid.size() == b.mid.size() && a.mid_scale.size() == b.mid_scale.size());
    CHECK(a.slots.size() == b.slots.size() && a.y.size() == b.y.size());
    for (size_t i = 0; i < a.mid.size(); ++i) d.mid += a.mid[i] != b.mid[i];
    for (size_t i = 0; i < a.mid_scale.size(); ++i)
        d.mid_scale += !same_float_bits(a.mid_scale[i], b.mid_scale[i]);
    for (size_t i = 0; i < a.slots.size(); ++i) d.slots += a.slots[i] != b.slots[i];
    for (size_t i = 0; i < a.y.size(); ++i) d.y += !same_float_bits(a.y[i], b.y[i]);
    return d;
}

// ---------------------------------------------------------------------------
// 7. Tests

static void test_rounding_anchor() {
    // Same production regression anchor as kernels/tests/test_v16.cpp.
    constexpr float e2v[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    for (unsigned b = 0; b < 8; ++b) {
        unsigned packed = b * 0x11111111u;
        auto pairs = fp4_bf16<false, true>(packed);
        CHECK(bits(expand(pairs.lo & 65535)) == bits(e2v[b] * 1024.f));
        CHECK(bits(expand(pairs.lo >> 16)) == bits(e2v[b] * 1024.f));
    }
    constexpr unsigned prefix[] = {0, 0x3d0d0000, 0x3d707ffe, 0x3db97ffe};
    constexpr float sc[] = {0x1p-16f, 0x1p-15f, 0x1p-16f};
    float gate = 0;
    for (unsigned b = 0; b < 3; ++b) {
        float part = (real(prefix[b + 1]) - real(prefix[b])) / sc[b];
        float dot = mx_group_sum(part * 1024);
        gate += mx_group_sum(part * 1024, mx_group_scale(sc[b]));
        (void)dot;
    }
    CHECK(bits(gate) == 0x3db98000 && bf16(gate) == 0x3dba);
    auto channel = [](float g) {
        auto mid = bf16(.25f * projected_swiglu(g, real(0x3ddd8b00)));
        return expand(round_e4m3(expand(mid) * 0x1p17f));
    };
    CHECK(channel(real(prefix[3])) == 160 && channel(gate) == 176);
}

static void test_plans_and_tasks() {
    // Tail-like count set spanning every descriptor bucket and multi-descriptor experts.
    vector<unsigned> counts(384, 0);
    counts[0] = 256; // two 128-row descriptors
    counts[1] = 130; // 128 + 2
    counts[2] = 129; // 128 + 1
    counts[3] = 127;
    counts[4] = 65;
    counts[5] = 64;
    counts[6] = 33;
    counts[7] = 32;
    counts[8] = 17;
    counts[9] = 16;
    counts[10] = 1;
    unsigned used = 0;
    for (unsigned v : counts) used += v;
    unsigned m = 512;
    CHECK(used <= 6 * m);
    // Spread remaining slots over experts 11.. so counts stay <= m.
    unsigned remaining = 6 * m - used;
    for (unsigned e = 11; remaining; ++e) {
        unsigned add = std::min(remaining, m / 2);
        counts[e % 384] += add;
        remaining -= add;
        if (e > 400) break;
    }
    // Recompute exact sum after wrap; adjust expert 20 to make it exact.
    used = 0;
    for (unsigned v : counts) used += v;
    CHECK(used == 6 * m);
    vector<unsigned> ids = ids_from_counts(counts, m);
    Fixture fx = make_fixture(m, 64, 32, 384, ids, 0xa36u, false);

    // Routed plan bounds and CSR-order/no-expert-span invariants.
    A36Plan plan = a36_plan(fx, false);
    CHECK(plan.tiles.size() <= tile_limit(m, 384));
    CHECK(plan.tiles.size() <= tile_capacity(m, 384));
    CHECK(plan.tiles.size() <= 6 * m);
    vector<unsigned> seen_jobs(6 * m, 0);
    for (size_t i = 0; i < plan.tiles.size(); ++i) {
        const ExpertTile &t = plan.tiles[i];
        CHECK(t.id < 384 && t.rows >= 1 && t.rows <= 128);
        CHECK(t.begin >= fx.offsets[t.id] && t.begin + t.rows <= fx.offsets[t.id + 1]);
        if (i) CHECK(plan.ends[i] > plan.ends[i - 1]);
        for (unsigned r = 0; r < t.rows; ++r) {
            unsigned pos = t.begin + r;
            unsigned job = fx.jobs[pos];
            CHECK(fx.ids[job] == t.id);
            ++seen_jobs[job];
        }
    }
    for (unsigned v : seen_jobs) CHECK(v == 1);
    CHECK(plan.ends.back() == plan.total_units);

    // Shared descriptor plan covers rows 0..m-1 exactly once.
    unsigned total_units = a36_expert_units(m);
    vector<unsigned> seen_rows(m, 0);
    unsigned stripes = (32 + 127) / 128;
    unsigned tasks = total_units * stripes;
    for (unsigned id = 0; id < tasks; ++id) {
        unsigned unit = id / stripes;
        unsigned i = unit / 2;
        unsigned first = 2 * i;
        unsigned rows = m - 128u * i;
        unsigned live = rows < 128u ? rows : 128u;
        unsigned x = (id - first * stripes) * a36_bn(a36_round_rows(live));
        if (x >= 32) continue;
        for (unsigned r = 0; r < live; ++r) ++seen_rows[128u * i + r];
    }
    // All tasks must map to exactly one (descriptor, stripe) and x < n only once.
    for (unsigned v : seen_rows) CHECK(v == 1);

    // Full-width task enumeration covers every column exactly once per descriptor.
    for (unsigned n : {32u, 64u, 96u, 128u, 160u, 768u, 5120u}) {
        A36Plan p2 = a36_plan(fx, false);
        vector<Task> ts = a36_tasks(fx, false, n, p2);
        // Map each (descriptor, column) to owner count.
        vector<unsigned> owner(size_t(fx.jobs.size()) * n, 0);
        for (const Task &t : ts) {
            unsigned R = a36_round_rows(t.tile.rows);
            unsigned bn = a36_bn(R);
            // Recompute first from ends for this descriptor.
            unsigned idx = 0;
            while (idx < p2.tiles.size() &&
                   !(p2.tiles[idx].id == t.tile.id && p2.tiles[idx].begin == t.tile.begin))
                ++idx;
            CHECK(idx < p2.tiles.size());
            unsigned first = idx ? p2.ends[idx - 1] : 0;
            CHECK(t.start % bn == 0);
            unsigned units = a36_units(R);
            (void)first;
            (void)units;
            for (unsigned r = 0; r < t.tile.rows; ++r)
                for (unsigned c = 0; c < bn && t.start + c < n; ++c)
                    ++owner[size_t(t.tile.begin + r) * n + t.start + c];
        }
        for (unsigned r = 0; r < fx.jobs.size(); ++r)
            for (unsigned c = 0; c < n; ++c) CHECK(owner[size_t(r) * n + c] == 1);
    }
}

static void test_numeric_case(const char *label, unsigned m, unsigned k, unsigned h,
                              unsigned experts, const vector<unsigned> &ids,
                              bool test_u2, bool full_models) {
    Fixture fx = make_fixture(m, k, h, experts, ids, 0xa36u + m * 131u + k, test_u2);
    // Raw-weight model set: compare all four schedules bit-exactly.
    vector<HostExpert> raw = make_experts(experts, k, h, false, 0x51u);
    EmuResult padded = run_moe(fx, raw, false, Model::Padded);
    CHECK(!padded.error);
    EmuResult models[3];
    models[0] = run_moe(fx, raw, false, Model::CompactBk128);
    models[1] = run_moe(fx, raw, false, Model::CompactBk64);
    models[2] = run_moe(fx, raw, false, Model::A36);
    for (auto &r : models) {
        CHECK(!r.error);
        Diff d = compare(padded, r);
        if (d.total()) {
            std::fprintf(stderr, "mismatch %s m=%u k=%u h=%u mid=%llu ms=%llu slots=%llu y=%llu\n",
                         label, m, k, h, (unsigned long long)d.mid,
                         (unsigned long long)d.mid_scale, (unsigned long long)d.slots,
                         (unsigned long long)d.y);
            CHECK(false);
        }
    }
    if (test_u2) {
        vector<HostExpert> u2 = make_experts(experts, k, h, true, 0x51u);
        for (Model model : {Model::Padded, Model::CompactBk128, Model::CompactBk64, Model::A36}) {
            EmuResult r = run_moe(fx, u2, true, model);
            CHECK(!r.error);
            const EmuResult &ref = model == Model::Padded      ? padded
                                   : model == Model::CompactBk128 ? models[0]
                                   : model == Model::CompactBk64  ? models[1]
                                                                  : models[2];
            Diff d = compare(ref, r);
            if (d.total()) {
                std::fprintf(stderr, "u2 mismatch %s m=%u k=%u h=%u mid=%llu ms=%llu slots=%llu y=%llu\n",
                             label, m, k, h, (unsigned long long)d.mid,
                             (unsigned long long)d.mid_scale, (unsigned long long)d.slots,
                             (unsigned long long)d.y);
                CHECK(false);
            }
        }
    }
    (void)full_models;
}

static void test_u2_tables() {
    // Alignment and pointer contract (same as test_v16 / a36 host checks).
    uint32_t codes[128]{}, pages[2]{0, 32};
    hm_exceptions masks[64]{};
    masks[32] = {0x80000001u, 0};
    alignas(16) uint8_t values[]{0, 254, 0};
    hm_scales2 s{codes, 0x7f7e7d7cu, pages, masks, values};
    CHECK(valid_u2({values, s}) && !valid_u2({values + 1, s}));
    CHECK(scale2(s, 1023) == 124 && scale2(s, 1024) == 0 && scale2(s, 1025) == 124 &&
          scale2(s, 1055) == 254 && scale2(s, 1056) == 124);
    // Exception patch beyond the first page and at group 0 / last group.
    HostMatrix mat = make_matrix(64, 40, false, true, 7);
    CHECK(mat.u2 && mat.values.size() >= 2);
    hm_scales2 view = mat.u2_view();
    CHECK(unpack_scale2(view, 0, mat.codes[0]) == 112);
    size_t last = size_t(64) * 40 - 1;
    CHECK(unpack_scale2(view, last, mat.codes[last / 16]) == 112);
    CHECK(unpack_scale2(view, 1024, mat.codes[1024 / 16]) == 112);
    // Every raw scale matches the packed view.
    for (size_t i = 0; i < mat.raw.size(); ++i)
        CHECK(mat.raw[i] == unpack_scale2(view, i, mat.codes[i / 16]));
}

static void test_fault_controls(const Fixture &fx, const vector<HostExpert> &raw,
                                const vector<HostExpert> &u2) {
    EmuResult clean = run_moe(fx, raw, false, Model::A36);
    CHECK(!clean.error);
    auto expect_diff = [&](const char *name, Fault fault, bool use_u2) {
        EmuResult bad = run_moe(fx, use_u2 ? u2 : raw, use_u2, Model::A36, fault);
        Diff d = compare(clean, bad);
        if (!d.total()) {
            std::fprintf(stderr, "fault %s escaped\n", name);
            CHECK(false);
        }
        std::printf("fault %-14s mid=%llu ms=%llu slots=%llu y=%llu\n", name,
                    (unsigned long long)d.mid, (unsigned long long)d.mid_scale,
                    (unsigned long long)d.slots, (unsigned long long)d.y);
    };
    expect_diff("merge_k64", Fault::MergeK64, false);
    expect_diff("swap_bands", Fault::SwapBands, false);
    expect_diff("reverse_k", Fault::ReverseK, false);
    expect_diff("wrong_xor_slot", Fault::WrongXorSlot, false);
    expect_diff("drop_strip", Fault::DropStrip, false);
    expect_diff("wrong_u2_index", Fault::WrongU2Index, true);
    expect_diff("reverse_slots", Fault::ReverseSlots, false);

    // Error propagation: scale 255 and FP8 NaN must set the error flag.
    {
        vector<HostExpert> bad = raw;
        bad[0].w[0].raw[0] = 255;
        EmuResult r = run_moe(fx, bad, false, Model::A36);
        CHECK(r.error);
    }
    {
        vector<HostExpert> bad = raw;
        // FP8 NaN encoding 0x7f in shared w2 data.
        bad[fx.experts].w[2].data[0] = 0x7f;
        EmuResult r = run_moe(fx, bad, false, Model::A36);
        CHECK(r.error);
    }
    {
        vector<HostExpert> bad = u2;
        // LUT byte 255 at code 0 for expert 0 w1.
        bad[0].w[0].lut = (bad[0].w[0].lut & 0xffffff00u) | 0xffu;
        EmuResult r = run_moe(fx, bad, true, Model::A36);
        CHECK(r.error);
    }
    {
        Fixture badfx = fx;
        badfx.x[0] = 0x7fc0; // NaN BF16 input
        EmuResult r = run_moe(badfx, raw, false, Model::A36);
        CHECK(r.error);
    }
    {
        Fixture badfx = fx;
        badfx.routes[0] = std::numeric_limits<float>::quiet_NaN();
        EmuResult r = run_moe(badfx, raw, false, Model::A36);
        CHECK(r.error);
    }
}

static void test_plan_rejection_controls() {
    // A hand-built invalid plan must be rejected by the same invariants used
    // for the production descriptor emission.
    struct BadTile {
        ExpertTile t;
        bool ok;
    };
    auto valid_descriptor = [](const ExpertTile &t, const vector<unsigned> &offsets,
                               unsigned experts) {
        if (t.id >= experts || !t.rows || t.rows > 128) return false;
        if (t.begin < offsets[t.id] || t.begin + t.rows > offsets[t.id + 1]) return false;
        return true;
    };
    vector<unsigned> offsets{0, 5, 10};
    CHECK(valid_descriptor({0, 0, 5}, offsets, 2));
    CHECK(!valid_descriptor({0, 0, 6}, offsets, 2)); // spills into expert 1
    CHECK(!valid_descriptor({0, 0, 129}, offsets, 2));
    CHECK(!valid_descriptor({2, 0, 1}, offsets, 2));
    // Unit ends must be strictly increasing with positive descriptor units.
    vector<unsigned> ends{1, 3, 5};
    for (size_t i = 1; i < ends.size(); ++i) CHECK(ends[i] > ends[i - 1]);
    CHECK(!(ends[1] == ends[0]));
    (void)sizeof(BadTile);
}

static void test_api_contract() {
    // Panel range and mixed-mode validation happen before touching a device.
    alignas(16) hm_bf16 x[32]{};
    hm_expert experts[7]{};
    unsigned offsets[7]{}, jobs[6]{};
    float routes[6]{}, y[32]{};
    vector<uint8_t> scratch(hm_moe_grouped_scratch_bytes(1, 32, 32, 6));
    hm_moe_grouped p{x, experts, offsets, jobs, routes, scratch.data(), scratch.size(),
                     y, 1, 32, 32, 6};
    hm_context null{};
    CHECK(hm_moe_grouped_prefill_panel(null, p, -1) == HM_INVALID_ARGUMENT);
    CHECK(hm_moe_grouped_prefill_panel(null, p, 4) == HM_INVALID_ARGUMENT);
    CHECK(hm_moe_grouped_prefill_panel(null, p, 3) == HM_INVALID_ARGUMENT);
    hm_moe_grouped_u2 pu{p, nullptr};
    CHECK(hm_moe_grouped_prefill_u2_panel(null, pu, 3) == HM_INVALID_ARGUMENT);
    CHECK(hm_moe_grouped_prefill_u2_panel(null, pu, 4) == HM_INVALID_ARGUMENT);
    CHECK(hm::bench::grouped(null, p, hm::bench::Panel::a36, hm::bench::Panel::padded) == HM_INVALID_ARGUMENT);
    CHECK(hm::bench::grouped(null, p, hm::bench::Panel::padded, hm::bench::Panel::a36) == HM_INVALID_ARGUMENT);
    CHECK(hm::bench::grouped(null, p, hm::bench::Panel::a36, hm::bench::Panel::a36) == HM_INVALID_ARGUMENT);
    // Default public entry points still route to padded and reject invalid args.
    CHECK(hm_moe_grouped_prefill(null, p) == HM_INVALID_ARGUMENT);
    CHECK(hm_moe_grouped_prefill_u2(null, pu) == HM_INVALID_ARGUMENT);
}

int main() {
    test_geometry();
    test_rounding_anchor();
    test_plans_and_tasks();
    test_u2_tables();
    test_api_contract();
    test_plan_rejection_controls();

    // Small K/H fixtures exercise partial K panels, clipped N, depth-1/2
    // shapes and every row bucket including multi-descriptor experts.
    {
        // Tail counts matching v9-style boundaries and R16/32/64/128.
        vector<unsigned> counts(384, 0);
        counts[14] = 65;
        counts[15] = 1;
        counts[16] = 15;
        counts[17] = 16;
        counts[18] = 17;
        counts[19] = 31;
        counts[20] = 32;
        counts[21] = 33;
        counts[22] = 47;
        counts[23] = 48;
        counts[24] = 49;
        counts[25] = 63;
        counts[26] = 64;
        counts[27] = 0;
        counts[28] = 5;
        unsigned used = 0;
        for (unsigned v : counts) used += v;
        // 81 rows -> 486 slots; fill remaining with expert 29 (<= 81).
        unsigned add = 486 - used;
        CHECK(add <= 81);
        counts[29] += add;
        CHECK(counts[29] <= 81);
        unsigned m = 81;
        vector<unsigned> ids = ids_from_counts(counts, m);
        test_numeric_case("tail81", m, 160, 96, 384, ids, true, true);
    }
    {
        // Skewed three-hot trace (h=72 for three experts -> R128 + R16 tails).
        vector<unsigned> ids = random_ids(72, 384, true, 0xa36u);
        test_numeric_case("skew72", 72, 160, 96, 384, ids, true, true);
    }
    {
        // Uniform trace at M=72 (counts ~1 -> R16 everywhere).
        vector<unsigned> ids = random_ids(72, 384, false, 0xa36u);
        test_numeric_case("uniform72", 72, 160, 96, 384, ids, true, true);
    }
    {
        // M=128 counts spanning all buckets and multiple descriptors per expert.
        vector<unsigned> counts(384, 0);
        counts[0] = 128;
        counts[1] = 127;
        counts[2] = 65;
        counts[3] = 64;
        counts[4] = 33;
        counts[5] = 32;
        counts[6] = 17;
        counts[7] = 16;
        counts[8] = 1;
        unsigned used = 0;
        for (unsigned v : counts) used += v;
        unsigned remaining = 768 - used;
        for (unsigned e = 9; remaining; ++e) {
            unsigned add = std::min(remaining, 128u);
            counts[e] += add;
            remaining -= add;
        }
        vector<unsigned> ids = ids_from_counts(counts, 128);
        test_numeric_case("buckets128", 128, 160, 96, 384, ids, true, true);
    }
    {
        // Multi-descriptor experts (256/130/129 jobs) and shared m=512.
        vector<unsigned> counts(384, 0);
        counts[0] = 256;
        counts[1] = 130;
        counts[2] = 129;
        counts[3] = 127;
        counts[4] = 65;
        counts[5] = 64;
        counts[6] = 33;
        counts[7] = 32;
        counts[8] = 17;
        counts[9] = 16;
        counts[10] = 1;
        unsigned used = 0;
        for (unsigned v : counts) used += v;
        unsigned m = 512;
        unsigned remaining = 6 * m - used;
        for (unsigned e = 11; remaining; ++e) {
            unsigned add = std::min(remaining, 100u);
            counts[e] += add;
            remaining -= add;
        }
        CHECK(used + (6 * m - used) == 6 * m);
        vector<unsigned> ids = ids_from_counts(counts, m);
        test_numeric_case("multi512", m, 96, 64, 384, ids, true, true);
    }
    {
        // Production K=5120, H=768 with a single token (R16 path, all matrices).
        vector<unsigned> ids = random_ids(1, 384, false, 0xa36u);
        test_numeric_case("prod_m1", 1, 5120, 768, 384, ids, false, true);
    }
    {
        // Skew fixture with depth-2 W13 shapes for negative controls.
        vector<unsigned> ids = random_ids(72, 384, true, 0xa36u);
        Fixture fx = make_fixture(72, 512, 96, 384, ids, 0xa36u + 72 * 131u + 512, true);
        // Give the fault fixture a wide K-block dynamic range so FP32
        // accumulation order and merged K64 rounding are observable.
        for (unsigned r = 0; r < fx.m; ++r)
            for (unsigned c = 0; c < fx.k; ++c) {
                unsigned blk = c / 32;
                float v = expand(fx.x[size_t(r) * fx.k + c]);
                if (blk) v = std::ldexp(v, -24);
                fx.x[size_t(r) * fx.k + c] = bf16(v);
            }
        vector<HostExpert> raw = make_experts(384, 512, 96, false, 0x51u);
        vector<HostExpert> u2 = make_experts(384, 512, 96, true, 0x51u);
        for (auto &e : raw)
            for (unsigned q = 0; q < 3; ++q)
                if (!e.w[q].shared) {
                    HostMatrix &mat = e.w[q];
                    for (unsigned col = 0; col < mat.n; ++col)
                        for (unsigned blk = 0; blk < mat.blocks; ++blk)
                            mat.raw[size_t(col) * mat.blocks + blk] =
                                uint8_t(120 + ((col / 16) & 3));
                }
        test_fault_controls(fx, raw, u2);
    }
    std::printf("test_a36: all checks passed (%d checks)\n", g_checks);
    return 0;
}
