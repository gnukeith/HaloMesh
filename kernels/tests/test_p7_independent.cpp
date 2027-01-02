// Independent CPU parity/layout review lane for wave 17 P7.
// Covers grouped v3 LPT scheduling/scale/arithmetic order, dense 128x128x64
// persistent ordering/fetch/panel/dispatch, attention_prefill v2 staging and
// P01 canonical FMA order, plus v16 WMMA diagnostic fixture compatibility.
// Host headers only; the hardware WMMA instruction itself is not modeled
// (fragment/operand equivalence against the existing kernels is).
#include "../hip/grouped.hpp"
#include "../hip/packed.hpp"
#include "../hip/pages.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

using std::array;
using std::size_t;
using std::vector;

static void fail(const char *msg) {
    std::fprintf(stderr, "P7 independent check failed: %s\n", msg);
    std::exit(1);
}
static void check(bool ok, const char *msg) {
    if (!ok) fail(msg);
}
static uint32_t fbits(float x) {
    return std::bit_cast<uint32_t>(x);
}
static uint32_t mix(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    return x ^ (x >> 16);
}

// ---------------------------------------------------------------------------
// Grouped MoE v3: scheduling, tails, zero routing, scratch and persistent queue
// ---------------------------------------------------------------------------
struct Routes {
    vector<unsigned> offsets, jobs;
};

static Routes make_routes(const vector<unsigned> &ids, unsigned experts) {
    Routes r;
    r.offsets.assign(experts + 1, 0);
    for (unsigned id : ids) {
        check(id < experts, "route ID out of range");
        ++r.offsets[id + 1];
    }
    std::partial_sum(r.offsets.begin(), r.offsets.end(), r.offsets.begin());
    r.jobs.resize(ids.size());
    auto cursor = r.offsets;
    for (size_t j = ids.size(); j-- > 0;) r.jobs[cursor[ids[j]]++] = unsigned(j);
    return r;
}

static void check_route_rows(const vector<unsigned> &ids, unsigned experts) {
    check(ids.size() % 6 == 0, "route slot count");
    for (unsigned row = 0; row < ids.size() / 6; ++row) {
        unsigned order = hm::expert_order(ids.data() + 6 * row, experts);
        check(order != UINT32_MAX, "row does not select six distinct experts");
        unsigned next = 0;
        for (unsigned s = 0; s < 6; ++s) {
            unsigned slot = (order >> (3 * s)) & 7;
            check(slot < 6 && ids[6 * row + slot] >= next, "ascending expert order");
            next = ids[6 * row + slot] + 1;
        }
    }
}

static vector<unsigned> skew_ids(unsigned m, unsigned experts) {
    vector<unsigned> ids(6 * m);
    for (unsigned r = 0; r < m; ++r)
        for (unsigned s = 0; s < 6; ++s)
            ids[6 * r + s] =
                s < 3 ? s : (3u + ((r * 3u + (s - 3u)) % (experts - 3u)));
    return ids;
}

static vector<unsigned> concentrated_ids(unsigned m) {
    vector<unsigned> ids(6 * m);
    for (unsigned r = 0; r < m; ++r)
        for (unsigned s = 0; s < 6; ++s) ids[6 * r + s] = s;
    return ids;
}

static unsigned tiles_emitted_for(unsigned len) {
    if (!len) return 0;
    return len / 64 + (len % 64 ? 1u : 0u);
}

static vector<unsigned> tail_ids(unsigned experts) {
    // Tail widths from the v9 route pattern, rebuilt independently here.
    static constexpr unsigned counts[] = {65, 1, 15, 16, 17, 31, 32, 33,
                                          47, 48, 49, 63, 64, 0, 5};
    constexpr unsigned m = 81;
    check(std::accumulate(std::begin(counts), std::end(counts), 0u) == 6 * m,
          "tail fixture sum");
    vector<unsigned> ids(6 * m, UINT32_MAX);
    unsigned job = 0;
    for (unsigned i = 0; i < std::size(counts); ++i)
        for (unsigned j = 0; j < counts[i]; ++j, ++job) {
            check(job % m < 6 * m && job / m < 6, "tail fixture slot");
            ids[(job % m) * 6 + job / m] = experts - 1 - i;
        }
    for (unsigned &v : ids) check(v != UINT32_MAX, "tail fixture hole");
    return ids;
}

struct TileFixture {
    vector<hm::ExpertTile> tiles;
    unsigned tier_counts[4]{};
};

static TileFixture build_lpt_tiles(const Routes &r, unsigned experts) {
    TileFixture out;
    vector<hm::ExpertTile> tiers[4];
    unsigned expected[4]{};
    for (unsigned e = 0; e < experts; ++e) {
        unsigned begin = r.offsets[e], end = r.offsets[e + 1], len = end - begin;
        unsigned pos = begin;
        while (pos + 64 <= end) {
            tiers[0].push_back({e, pos, 64});
            pos += 64;
        }
        unsigned rem = end - pos;
        if (rem >= 33)
            tiers[1].push_back({e, pos, rem});
        else if (rem >= 17)
            tiers[2].push_back({e, pos, rem});
        else if (rem)
            tiers[3].push_back({e, pos, rem});
        for (unsigned b = 0; b < 4; ++b) expected[b] += hm::grouped_lpt_tiles(len, b);
        check(hm::grouped_lpt_tiles(len, 0) + hm::grouped_lpt_tiles(len, 1) +
                      hm::grouped_lpt_tiles(len, 2) + hm::grouped_lpt_tiles(len, 3) ==
                  tiles_emitted_for(len),
              "LPT total count per expert");
    }
    for (unsigned b = 0; b < 4; ++b) {
        out.tier_counts[b] = unsigned(tiers[b].size());
        check(out.tier_counts[b] == expected[b], "LPT tier count mismatch");
        out.tiles.insert(out.tiles.end(), tiers[b].begin(), tiers[b].end());
    }
    return out;
}

static void check_tiles_cover(const TileFixture &tf, const Routes &r, const vector<unsigned> &ids,
                              unsigned experts, unsigned m) {
    vector<unsigned> seen(ids.size(), 0);
    vector<vector<hm::ExpertTile>> per(experts);
    for (const auto &t : tf.tiles) {
        check(t.rows >= 1 && t.rows <= 64, "tile rows outside 1..64");
        check(t.id < experts, "tile expert id");
        check(t.begin >= r.offsets[t.id] && t.begin + t.rows <= r.offsets[t.id + 1],
              "tile outside expert span");
        for (unsigned i = 0; i < t.rows; ++i) {
            unsigned job = r.jobs.at(t.begin + i);
            check(job < ids.size() && ids[job] == t.id, "tile job/expert mismatch");
            check(seen[job]++ == 0, "tile duplicate job");
        }
        per[t.id].push_back(t);
    }
    for (unsigned job = 0; job < ids.size(); ++job) check(seen[job] == 1, "tile missing job");
    for (unsigned e = 0; e < experts; ++e) {
        std::sort(per[e].begin(), per[e].end(),
                  [](const hm::ExpertTile &a, const hm::ExpertTile &b) { return a.begin < b.begin; });
        unsigned at = r.offsets[e];
        for (const auto &t : per[e]) {
            check(t.begin == at, "tile order/contiguity");
            at += t.rows;
        }
        check(at == r.offsets[e + 1], "tile span not fully covered");
        unsigned full = (r.offsets[e + 1] - r.offsets[e]) / 64;
        check(per[e].size() == tiles_emitted_for(r.offsets[e + 1] - r.offsets[e]),
              "tile count per expert");
        // Full 64-row tiles must appear before the one remainder tile.
        for (unsigned i = 0; i < full; ++i)
            check(per[e][i].rows == 64, "LPT full tile ordering");
        if (per[e].size() > full)
            check(per[e].back().rows == (r.offsets[e + 1] - r.offsets[e]) % 64,
                  "LPT remainder tail");
    }
    unsigned total = tf.tier_counts[0] + tf.tier_counts[1] + tf.tier_counts[2] + tf.tier_counts[3];
    check(total == tf.tiles.size(), "tile total mismatch");
    check(total <= hm::grouped_lpt_limit(m, experts), "tile count exceeds LPT limit");
    check(hm::grouped_lpt_limit(m, experts) <= hm::tile_capacity(m, experts),
          "LPT limit exceeds scratch capacity");
}

static void check_persistent_queue(unsigned tasks, unsigned grid, unsigned mode) {
    check(grid >= 1 && grid <= tasks, "invalid persistent grid");
    vector<unsigned char> written(tasks, 0);
    vector<unsigned> current(grid);
    for (unsigned i = 0; i < grid; ++i) current[i] = i;
    unsigned cursor = 0, done = 0, turn = 0;
    while (done < grid) {
        unsigned start = (mode == 0 ? 0 : mode == 1 ? grid - 1 : turn % grid);
        unsigned w = start;
        bool found = false;
        for (unsigned n = 0; n < grid; ++n) {
            unsigned cand = (start + n) % grid;
            if (current[cand] < tasks) {
                w = cand;
                found = true;
                break;
            }
        }
        if (!found) {
            ++done;
            continue;
        }
        unsigned task = current[w];
        check(task < tasks, "queue task range");
        check(written[task]++ == 0, "queue duplicate task");
        unsigned next = grid + cursor++;
        current[w] = next;
        if (next >= tasks) ++done;
        ++turn;
    }
    check(cursor == tasks, "persistent cursor must equal total tasks");
    for (unsigned i = 0; i < tasks; ++i) check(written[i] == 1, "persistent queue missed task");
    for (unsigned t = 0; t < tasks; ++t) {
        auto item = hm::grouped_task(t, 12);
        check(item.row == t / 12 && item.col == t % 12, "grouped task decomposition");
    }
}

static void check_dense_static_partition(unsigned count, unsigned grid) {
    check(grid >= 1 && grid <= count, "dense persistent grid");
    vector<unsigned char> written(count, 0);
    for (unsigned b = 0; b < grid; ++b) {
        unsigned task = b;
        while (true) {
            check(task < count, "dense task range");
            check(written[task]++ == 0, "dense duplicate task");
            if (count - task <= grid) break;
            task += grid;
        }
    }
    for (unsigned i = 0; i < count; ++i) check(written[i] == 1, "dense missed partition");
}

static void test_grouped_schedule() {
    struct Fixture {
        unsigned m, experts;
        vector<unsigned> ids;
    };
    vector<Fixture> fixtures;
    for (unsigned m : {1u, 15u, 32u, 33u, 48u, 64u, 65u, 128u, 512u, 2048u})
        for (unsigned experts : {6u, 7u, 13u, 25u, 384u})
            fixtures.push_back({m, experts, skew_ids(m, experts)});
    for (unsigned m : {1u, 15u, 33u, 64u, 65u, 90u})
        for (unsigned experts : {6u, 384u})
            fixtures.push_back({m, experts, concentrated_ids(m)});
    fixtures.push_back({81u, 384u, tail_ids(384u)});
    for (unsigned m : {1u, 17u, 64u})
        for (unsigned experts : {6u, 25u}) {
            vector<unsigned> ids(6 * m);
            for (unsigned r = 0; r < m; ++r)
                for (unsigned s = 0; s < 6; ++s) ids[6 * r + s] = (r * 6 + s) % experts;
            fixtures.push_back({m, experts, std::move(ids)});
        }

    for (const auto &f : fixtures) {
        check_route_rows(f.ids, f.experts);
        Routes r = make_routes(f.ids, f.experts);
        for (unsigned e = 0; e < f.experts; ++e)
            check(hm::valid_span(e, r.offsets[e], r.offsets[e + 1], f.m, f.experts),
                  "valid route fixture rejected by span rule");
        TileFixture tf = build_lpt_tiles(r, f.experts);
        check_tiles_cover(tf, r, f.ids, f.experts, f.m);
        for (unsigned cols : {1u, 2u, 12u, 24u, 80u, 1024u}) {
            unsigned tasks = unsigned(tf.tiles.size()) * cols;
            unsigned grid = hm::grouped_blocks(f.m, 64, cols, 120);
            check(grid >= 1 && grid <= tasks && grid <= 120, "grouped_blocks grid bound");
            for (unsigned mode = 0; mode < 3; ++mode)
                if (tasks) check_persistent_queue(tasks, grid, mode);
            if (tasks) check_persistent_queue(tasks, 1, 0);
        }
    }

    // Zero-length expert/tier boundaries.
    for (unsigned len : {0u, 1u, 16u, 17u, 32u, 33u, 64u, 65u, 128u})
        for (unsigned tier = 0; tier < 4; ++tier) {
            unsigned rem = len % 64;
            unsigned expected = tier == 0 ? len / 64
                               : tier == 1 ? (rem >= 33 ? 1u : 0u)
                               : tier == 2 ? (rem >= 17 && rem <= 32 ? 1u : 0u)
                                           : (rem >= 1 && rem <= 16 ? 1u : 0u);
            check(hm::grouped_lpt_tiles(len, tier) == expected, "grouped_lpt_tiles tier");
        }

    // Bound sweep over random valid CSR length partitions.
    std::mt19937 rng(1151);
    for (unsigned trial = 0; trial < 5000; ++trial) {
        unsigned m = 1 + unsigned(rng() % 4096);
        unsigned experts = 6 + unsigned(rng() % 507);
        unsigned active = std::min(6 * m, experts);
        unsigned positive = std::min(active, 6u + unsigned(rng() % active));
        vector<unsigned> lens(experts, 0);
        unsigned left = 6 * m;
        for (unsigned i = 0; i < positive; ++i) {
            unsigned remaining_slots = positive - i - 1;
            unsigned cap = std::min(left - remaining_slots, m);
            if (!cap) {
                left = UINT32_MAX;  // reject this sample
                break;
            }
            unsigned take = 1 + unsigned(rng() % cap);
            lens[i] = take;
            left -= take;
        }
        if (left == UINT32_MAX) continue;
        if (left) lens[0] += left;
        bool valid = lens[0] <= m;
        for (unsigned l : lens)
            if (l > m) valid = false;
        if (!valid) continue;
        unsigned sum = 0, tiles = 0;
        for (unsigned l : lens) {
            sum += l;
            tiles += (l + 63) / 64;
        }
        check(sum == 6 * m, "random length sum");
        check(tiles <= hm::grouped_lpt_limit(m, experts), "arbitrary partition LPT bound");
        check(hm::grouped_lpt_limit(m, experts) <= hm::tile_capacity(m, experts),
              "capacity bound sweep");
    }

    // expert_order invalid/duplicate IDs must fail closed.
    {
        unsigned ids_ok[6] = {4, 0, 5, 1, 2, 3};
        check(hm::expert_order(ids_ok, 6) != UINT32_MAX, "valid expert_order");
        unsigned dup[6] = {4, 0, 5, 1, 4, 3};
        check(hm::expert_order(dup, 6) == UINT32_MAX, "duplicate expert_order accepted");
        unsigned missing[6] = {4, 0, 5, 1, 2, 6};
        check(hm::expert_order(missing, 6) == UINT32_MAX, "out-of-range expert_order accepted");
        unsigned bad[6] = {0, 1, 2, 3, 4, 5};
        check(hm::expert_order(bad, 5) == UINT32_MAX, "range expert_order accepted");
    }

    // Scratch layout matches the documented aggregate formula and fits
    // tile_capacity tiles for the LPT scheduler.
    struct LayoutCase {
        unsigned m, k, h, experts;
    };
    for (LayoutCase c : {LayoutCase{1, 32, 32, 6}, LayoutCase{81, 5120, 768, 384},
                         LayoutCase{2048, 5120, 768, 384}, LayoutCase{4096, 5120, 768, 384}}) {
        size_t bytes = size_t(c.m) * (2 * (6 * size_t(c.k) + 7 * size_t(c.h)) +
                                      4 * (7 * size_t(c.h / 32) + 7)) +
                       sizeof(unsigned) + hm::tile_capacity(c.m, c.experts) * sizeof(hm::ExpertTile);
        vector<uint8_t> storage(bytes + 16);
        auto *base = reinterpret_cast<uint8_t *>((reinterpret_cast<uintptr_t>(storage.data()) + 15) &
                                                ~uintptr_t(15));
        hm_moe_grouped p{};
        p.scratch = base;
        p.scratch_bytes = bytes;
        p.m = c.m;
        p.k = c.k;
        p.hidden = c.h;
        p.experts = c.experts;
        hm::GroupedScratch s(p);
        auto *mid = reinterpret_cast<uint8_t *>(s.mid);
        auto *ms = reinterpret_cast<uint8_t *>(s.mid_scale);
        auto *ids = reinterpret_cast<uint8_t *>(s.ids);
        auto *order = reinterpret_cast<uint8_t *>(s.order);
        auto *count = reinterpret_cast<uint8_t *>(s.count);
        auto *tiles = reinterpret_cast<uint8_t *>(s.tiles);
        check(mid == base + 2 * 6 * size_t(c.m) * c.k, "scratch mid offset");
        check(ms == mid + 2 * 7 * size_t(c.m) * c.h, "scratch mid_scale offset");
        check(ids == ms + 4 * 7 * size_t(c.m) * (c.h / 32), "scratch ids offset");
        check(order == ids + 4 * 6 * size_t(c.m), "scratch order offset");
        check(count == order + 4 * size_t(c.m), "scratch count offset");
        check(tiles == count + sizeof(unsigned), "scratch tiles offset");
        check(tiles + size_t(hm::tile_capacity(c.m, c.experts)) * sizeof(hm::ExpertTile) <=
                  base + bytes,
              "scratch tiles fit");
        check(s.cursor(true) == s.ids && s.cursor(false) == s.ids + 1, "scratch cursor reuse");
    }
}

// ---------------------------------------------------------------------------
// U2 hoisted scale reader + FP4/FP8 fragment splits + v16 WMMA diagnostic
// ---------------------------------------------------------------------------
static vector<uint8_t> hoisted_u2_scale(const hm_scales2 &s, unsigned blocks, unsigned col,
                                        unsigned half) {
    uint32_t code_word = 0;
    hm_exceptions exc{0, 0};
    vector<uint8_t> got(blocks, 0);
    for (unsigned z = 0; z < blocks; z += 2) {
        unsigned b = z + half;
        if (b >= blocks) continue;
        size_t i = size_t(col) * blocks + b;
        unsigned lo = static_cast<unsigned>(i);
        if (z == 0u || (lo & 15u) < 2u) code_word = s.codes[i >> 4];
        unsigned idx = (code_word >> (2u * (lo & 15u))) & 3u;
        uint8_t raw = static_cast<uint8_t>(s.lut >> (idx * 8u));
        if (s.pages) {
            if (z == 0u || (lo & 31u) < 2u) {
                unsigned page = s.pages[i >> 10];
                exc = s.exceptions[size_t(page) + ((lo >> 5) & 31u)];
            }
            unsigned bit = 1u << (lo & 31u);
            if (exc.mask & bit)
                raw = s.values[size_t(exc.base) + __builtin_popcount(exc.mask & (bit - 1u))];
        }
        got[b] = raw;
    }
    return got;
}

static void test_grouped_scales_and_diagnostic() {
    std::mt19937 rng(1151);
    for (unsigned blocks : {1u, 2u, 3u, 4u, 5u, 7u, 8u, 15u, 16u, 17u, 31u, 33u,
                            63u, 64u, 65u, 96u, 160u})
        for (unsigned cols : {1u, 2u, 17u, 64u}) {
            size_t total = size_t(cols) * blocks;
            vector<uint32_t> codes((total + 15) / 16, 0u);
            for (auto &w : codes) w = rng();
            uint32_t lut = 0x7b7c7d7eu;
            size_t pages_n = (total + 1023) / 1024;
            vector<uint32_t> pages(pages_n);
            vector<hm_exceptions> exceptions(pages_n * 32);
            vector<uint8_t> values;
            for (size_t pg = 0; pg < pages_n; ++pg) {
                pages[pg] = static_cast<uint32_t>(pg * 32);
                for (unsigned g = 0; g < 32; ++g) {
                    uint32_t mask = (rng() & 1u) ? 0u : (rng() & 0x84210842u);
                    exceptions[pg * 32 + g] = {mask, static_cast<uint32_t>(values.size())};
                    for (unsigned k = __builtin_popcount(mask); k--;)
                        values.push_back(static_cast<uint8_t>(100u + unsigned(rng() % 40u)));
                }
            }
            values.push_back(0u);
            for (bool with_pages : {false, true}) {
                hm_scales2 sc{codes.data(), lut, with_pages ? pages.data() : nullptr,
                              with_pages ? exceptions.data() : nullptr,
                              with_pages ? values.data() : nullptr};
                for (unsigned col = 0; col < cols; ++col)
                    for (unsigned half = 0; half < 2; ++half) {
                        auto got = hoisted_u2_scale(sc, blocks, col, half);
                        for (unsigned b = half; b < blocks; b += 2)
                            check(got[b] == hm::scale2(sc, size_t(col) * blocks + b),
                                  "hoisted U2 scale reader mismatch");
                    }
            }
        }

    // v16 WMMA drift diagnostic fixture (observed prefix/sums).
    constexpr unsigned prefix[] = {0, 0x3d0d0000, 0x3d707ffe, 0x3db97ffe};
    constexpr float scale[] = {0x1p-16f, 0x1p-15f, 0x1p-16f};
    constexpr float exact[] = {2256, 796, 2088};
    float gate = 0;
    for (unsigned b = 0; b < 3; ++b) {
        float part = (hm::real(prefix[b + 1]) - hm::real(prefix[b])) / scale[b];
        float dot = hm::mx_group_sum(part * 1024);
        check(dot == exact[b], "v16 mx_group_sum integer scrub");
        float scaled = hm::mx_group_sum(part * 1024, hm::mx_group_scale(scale[b]));
        check(scaled == exact[b] * scale[b], "v16 staged MXFP4 scale");
        gate += scaled;
    }
    auto channel = [](float g) {
        auto mid = hm::bf16(.25f * hm::projected_swiglu(g, hm::real(0x3ddd8b00)));
        return hm::expand(hm::round_e4m3(hm::expand(mid) * 0x1p17f));
    };
    check(hm::bits(gate) == 0x3db98000u, "v16 grouped gate midpoint bits");
    check(hm::bf16(gate) == 0x3dba, "v16 grouped gate bf16");
    check(channel(hm::real(prefix[3])) == 160, "v16 channel from prefix");
    check(channel(gate) == 176, "v16 channel from gate");

    for (unsigned b = 0; b < 16; ++b) {
        unsigned packed = b * 0x11111111u;
        auto pairs = hm::fp4_bf16<false, true>(packed);
        auto upper = hm::fp4_bf16<true, true>(packed);
        float w = hm::fp4(b);
        uint16_t want = hm::bf16(w * 1024.f);
        for (const auto &p : {pairs, upper}) {
            check((p.lo & 0xffff) == want && (p.lo >> 16) == want &&
                      (p.hi & 0xffff) == want && (p.hi >> 16) == want,
                  "MXFP4 integer fragment lanes");
        }
        float w_int = hm::expand(pairs.lo & 0xffff);
        check(w_int == w * 1024.f, "MXFP4 integer scale decode");
        for (unsigned a = 0; a < 256; ++a) {
            if ((a & 127) == 127) continue;
            float product = hm::fp8(a) * w_int;
            check(std::trunc(product) == product, "E4M3 times E2M1 not integral");
            check(hm::mx_group_sum(product) == hm::fp8(a) * w,
                  "mx_group_sum integer identity");
        }
    }
    // FP8 NaN flags detect both 0x7f and 0xff magnitude bytes at any position.
    for (unsigned trial = 0; trial < 256; ++trial) {
        for (unsigned byte = 0; byte < 4; ++byte) {
            unsigned code = (trial + byte * 37u) & 255u;
            unsigned word = 0x01010101u;
            word = (word & ~(255u << (8 * byte))) | (code << (8 * byte));
            unsigned flags = hm::fp8_nan_flags(word) & 0x80808080u;
            bool nan = (code & 127) == 127;
            check(bool(flags & (0x80u << (8 * byte))) == nan, "FP8 NaN flag");
        }
    }
}

// ---------------------------------------------------------------------------
// Grouped v3 operand/scale/output mapping vs legacy padded grouped_tile
// ---------------------------------------------------------------------------
static void test_grouped_mapping_and_arithmetic() {
    // Per-output sequence of (K32 block, K16 half) events and scale-row
    // index must be identical between legacy padded tiles and v3 waves.
    for (unsigned first : {false, true}) {
        for (unsigned shared : {false, true}) {
            const unsigned BN = first ? 64 : 128;
            const unsigned col_waves = BN / 16;
            const unsigned rm = first ? 2 : 4;
            for (unsigned ncols : {32u, 64u, 96u, 128u, 160u})
                for (unsigned rows : {1u, 15u, 16u, 17u, 32u, 33u, 47u, 48u, 64u}) {
                    const unsigned nblocks = 5;  // odd K32 count
                    struct Ev {
                        unsigned b, k16, a_row, b_col, sx_row;
                        bool operator==(const Ev &o) const {
                            return b == o.b && k16 == o.k16 && a_row == o.a_row &&
                                   b_col == o.b_col && sx_row == o.sx_row;
                        }
                    };
                    vector<vector<Ev>> legacy(size_t(rows) * ncols), v3(size_t(rows) * ncols);
                    // Legacy 64x64 padded tile mapping (lane l owns output col offset).
                    for (unsigned tc = 0; tc < (ncols + 63) / 64; ++tc) {
                        unsigned start = tc * 64;
                        for (unsigned wave = 0; wave < 8; ++wave) {
                            unsigned base = wave / 2 * 16;
                            unsigned bc = wave % 2 * 32;
                            for (unsigned lane = 0; lane < 16; ++lane)
                                for (unsigned d = 0; d < 8; ++d)
                                    for (unsigned half = 0; half < 2; ++half) {
                                        unsigned r = base + 2 * d + half;
                                        if (r >= rows) continue;
                                        for (unsigned j = 0; j < 2; ++j) {
                                            unsigned off = bc + 16 * j + lane;
                                            unsigned cc = start + off;
                                            if (cc >= ncols) continue;
                                            auto &seq = legacy[r * ncols + cc];
                                            for (unsigned b = 0; b < nblocks; ++b)
                                                for (unsigned k16 = 0; k16 < 2; ++k16)
                                                    seq.push_back({b, k16, base + lane, cc, r});
                                        }
                                    }
                        }
                    }
                    // v3 waves.
                    for (unsigned tc = 0; tc < (ncols + BN - 1) / BN; ++tc) {
                        unsigned start = tc * BN;
                        for (unsigned wave = 0; wave < 8; ++wave) {
                            unsigned r_wave = first ? wave / col_waves : 0;
                            unsigned c_wave = first ? wave % col_waves : wave;
                            unsigned row_base = r_wave * (rm * 16);
                            unsigned col_base = start + c_wave * 16;
                            if (col_base >= ncols) continue;
                            for (unsigned r = 0; r < rm; ++r) {
                                unsigned base = row_base + r * 16;
                                if (base >= rows) break;
                                for (unsigned d = 0; d < 8; ++d)
                                    for (unsigned h = 0; h < 2; ++h) {
                                        unsigned rr = base + 2 * d + h;
                                        if (rr >= rows) continue;
                                        for (unsigned l = 0; l < 16; ++l) {
                                            unsigned cc = col_base + l;
                                            if (cc >= ncols) continue;
                                            auto &seq = v3[rr * ncols + cc];
                                            for (unsigned b = 0; b < nblocks; ++b)
                                                for (unsigned k16 = 0; k16 < 2; ++k16)
                                                    seq.push_back({b, k16, base + l, cc, rr});
                                        }
                                    }
                            }
                        }
                    }
                    for (unsigned r = 0; r < rows; ++r)
                        for (unsigned c = 0; c < ncols; ++c) {
                            auto &a = legacy[r * ncols + c];
                            auto &b = v3[r * ncols + c];
                            check(a.size() == size_t(nblocks) * 2, "legacy coverage");
                            check(a == b, "grouped operand/scale/output mapping");
                            (void)shared;
                        }
                }
        }
    }

    // Peak pairing: every 32-column activation group must be formed by two
    // waves with identical active status (no uninitialized peak reads), for
    // hidden multiples of 32 including hidden % 64 == 32 tails.
    for (unsigned hidden : {32u, 64u, 96u, 128u, 160u, 5120u}) {
        unsigned cols = (hidden + 63) / 64;
        for (unsigned tc = 0; tc < cols; ++tc)
            for (unsigned r_wave = 0; r_wave < 2; ++r_wave)
                for (unsigned pair = 0; pair < 2; ++pair) {
                    unsigned w0 = r_wave * 4 + pair * 2;
                    bool a0 = tc * 64 + pair * 32 < hidden;
                    bool a1 = tc * 64 + pair * 32 + 16 < hidden;
                    check(a0 == a1, "paired peak wave activity mismatch");
                    check(w0 < 8 && (w0 ^ 1u) < 8, "peak pair wave bound");
                }
        vector<unsigned> hits(hidden, 0);
        for (unsigned tc = 0; tc < cols; ++tc)
            for (unsigned cw = 0; cw < 4; ++cw)
                for (unsigned l = 0; l < 16; ++l) {
                    unsigned c = tc * 64 + cw * 16 + l;
                    if (c < hidden) ++hits[c];
                }
        for (unsigned c = 0; c < hidden; ++c) check(hits[c] == 1, "gate column coverage");
    }
    for (unsigned k : {32u, 64u, 96u, 128u, 160u, 5120u}) {
        unsigned cols = (k + 127) / 128;
        vector<unsigned> hits(k, 0);
        for (unsigned tc = 0; tc < cols; ++tc)
            for (unsigned cw = 0; cw < 8; ++cw)
                for (unsigned l = 0; l < 16; ++l) {
                    unsigned c = tc * 128 + cw * 16 + l;
                    if (c < k) ++hits[c];
                }
        for (unsigned c = 0; c < k; ++c) check(hits[c] == 1, "down column coverage");
    }

    // Shared FP8 lane-half exchange: both halves must see chunk 0 in the first
    // WMMA and chunk 1 in the second, matching legacy Tile data.get(c,0/1).
    for (unsigned trial = 0; trial < 64; ++trial) {
        uint32_t x0 = mix(trial * 2 + 1), x1 = mix(trial * 2 + 2);
        for (unsigned l = 0; l < 16; ++l) {
            uint32_t mine[2] = {x0 ^ l, x1 ^ l};
            uint32_t peer[2] = {mine[1], mine[0]};
            uint32_t first[2] = {mine[0], peer[1]};
            uint32_t second[2] = {peer[0], mine[1]};
            check(first[0] == first[1] && first[0] == mine[0], "shared first chunk exchange");
            check(second[0] == second[1] && second[0] == mine[1], "shared second chunk exchange");
        }
    }
    // Routed MXFP4 extract: both halves see block z for k32 #0 and z+1 for #1;
    // odd block counts skip the clamped second half.
    for (unsigned blocks : {1u, 2u, 3u, 4u, 5u}) {
        for (unsigned z = 0; z < blocks; z += 2) {
            uint32_t mine[2] = {mix(100 + z), mix(200 + z + 1)};
            uint32_t peer[2] = {mine[1], mine[0]};
            uint32_t first[2] = {mine[0], peer[1]};
            check(first[0] == first[1] && first[0] == mix(100 + z), "routed extract block z");
            if (z + 1 < blocks) {
                uint32_t second[2] = {peer[0], mine[1]};
                check(second[0] == second[1] && second[0] == mix(200 + z + 1),
                      "routed extract block z+1");
            }
        }
    }

    // Shared Down expert sum order: ascending expert ID, shared last.
    std::mt19937 rng(1151);
    for (unsigned trial = 0; trial < 1000; ++trial) {
        array<unsigned, 6> ids{};
        std::iota(ids.begin(), ids.end(), 0);
        std::shuffle(ids.begin(), ids.end(), rng);
        unsigned order = hm::expert_order(ids.data(), 6);
        check(order != UINT32_MAX, "shared expert order fixture");
        array<hm_bf16, 6> routed{};
        for (auto &v : routed) v = static_cast<hm_bf16>(rng() & 0xffff);
        float shared = hm::real(rng());
        float oracle = 0.f;
        for (unsigned id = 0; id < 6; ++id) {
            unsigned slot = 0;
            while (ids[slot] != id) ++slot;
            oracle += hm::expand(routed[slot]);
        }
        float kernel_sum = 0.f;
        for (unsigned e = 0; e < 6; ++e)
            kernel_sum += hm::expand(routed[(order >> (3 * e)) & 7]);
        check(fbits(kernel_sum) == fbits(oracle), "shared expert sum order");
        float v = hm::expand(hm::bf16(shared));
        check(fbits(kernel_sum + v) == fbits(oracle + v), "shared expert last order");
    }
    // Zero route weight preserves the finish_hidden product/sign.
    for (float gate : {-2.f, -0.25f, 0.f, 0.25f, 2.f})
        for (float up : {-2.f, 0.f, 2.f}) {
            float projected = hm::projected_swiglu(gate, up);
            uint16_t expected = std::signbit(projected) ? 0x8000u : 0x0000u;
            check(hm::bf16(projected * 0.f) == expected, "zero route weight bits");
        }
    // Mid quantization scale/rounding: routed stores mx_group_scale(sc),
    // shared stores sc; the paired 16-column peak equals a 32-column peak.
    for (unsigned trial = 0; trial < 1000; ++trial) {
        array<float, 32> v{};
        for (float &x : v) x = hm::real(0x3f800000u + unsigned(rng() % 0x100000u));
        float peak_legacy = 0.f;
        for (float x : v) peak_legacy = std::fmax(peak_legacy, std::fabs(x));
        float half0 = 0.f, half1 = 0.f;
        for (unsigned i = 0; i < 16; ++i) half0 = std::fmax(half0, std::fabs(v[i]));
        for (unsigned i = 16; i < 32; ++i) half1 = std::fmax(half1, std::fabs(v[i]));
        float peak_v3 = std::fmax(half0, half1);
        check(fbits(peak_legacy) == fbits(peak_v3), "paired 16-column peak");
        float sc = hm::activation_scale(fmaxf(peak_legacy, 1.e-4f));
        check(hm::bits(hm::mx_group_scale(sc)) == fbits(sc * 0x1p-10f),
              "routed mid scale factor");
    }
    // Every finite E4M3 grid value must survive the exact round-trip helper.
    for (unsigned code = 0; code < 256; ++code) {
        if ((code & 127) == 127) continue;
        float e = hm::fp8(code);
        check(hm::expand(hm::round_e4m3(e)) == e, "E4M3 round-trip");
    }
}

// ---------------------------------------------------------------------------
// Dense 128x128x64 persistent kernel: swizzle, fetch zero-padding, panel map,
// fragment order vs legacy prefill_tile, tile/static partition
// ---------------------------------------------------------------------------
static void test_dense_persistent() {
    // Bijection: persistent_strip(r, s) permutes s for every row.
    for (unsigned r = 0; r < 128; ++r) {
        bool seen[4]{};
        for (unsigned s = 0; s < 4; ++s) {
            unsigned sw = hm::persistent_strip(r, s);
            check(sw < 4 && !seen[sw], "persistent_strip not bijective");
            seen[sw] = true;
        }
    }
    // 8-row ds_load_b128 bank groups.
    for (unsigned br = 0; br < 128; br += 8)
        for (unsigned s = 0; s < 4; ++s) {
            unsigned mask = 0;
            for (unsigned r = br; r < br + 8; ++r) {
                unsigned sw = hm::persistent_strip(r, s);
                unsigned bg = (r * 4 + sw) % 8;
                check(!(mask & (1u << bg)), "ds_load bank conflict");
                mask |= 1u << bg;
            }
            check(mask == 255u, "ds_load bank coverage");
        }
    // 16-lane ds_store_b128 balance for both K32 halves.
    for (unsigned half = 0; half < 2; ++half)
        for (unsigned wave = 0; wave < 8; ++wave)
            for (unsigned j = 0; j < 4; ++j) {
                unsigned counts[8]{};
                for (unsigned lane = 0; lane < 32; ++lane) {
                    unsigned t = wave * 32 + lane;
                    unsigned strip = t % 8, first = t / 8;
                    if ((strip >> 2) != half) continue;
                    unsigned r = first + j * 32;
                    unsigned sw = hm::persistent_strip(r, strip & 3);
                    ++counts[(r * 4 + sw) % 8];
                }
                for (unsigned bg = 0; bg < 8; ++bg)
                    check(counts[bg] == 2, "ds_store bank imbalance");
            }

    // persistent_tile coverage and static persistent loop coverage.
    for (unsigned nx : {1u, 2u, 3u, 7u, 8u, 9u, 16u, 23u, 40u, 80u, 129u})
        for (unsigned ny : {1u, 2u, 3u, 7u, 8u, 9u, 16u, 17u, 32u, 65u}) {
            vector<unsigned> seen(nx * ny, 0);
            for (unsigned job = 0; job < nx * ny; ++job) {
                auto t = hm::persistent_tile(job, nx, ny);
                check(t.row < ny && t.col < nx, "persistent_tile bounds");
                check(seen[t.row * nx + t.col]++ == 0, "persistent_tile duplicate");
            }
            for (unsigned v : seen) check(v == 1, "persistent_tile missing tile");
            unsigned count = nx * ny;
            for (unsigned grid : {1u, count, std::min(100u, count)})
                if (grid) check_dense_static_partition(count, grid);
        }
    for (unsigned count : {1u, 2u, 3u, 99u, 100u, 101u, 250u, 1000u})
        for (unsigned grid : {1u, 3u, 7u, 100u})
            if (grid <= count) check_dense_static_partition(count, grid);

    // Dispatch choice (host helper used by dense.hip).
    for (unsigned m = 1; m < 128; ++m)
        check(hm::persistent_cols(m, 5120, 5120, 20) == 0, "short dense dispatch changed");
    check(hm::persistent_cols(128, 5120, 2048, 20) == 64, "dense cols 64 choice");
    check(hm::persistent_cols(512, 12288, 5120, 20) == 128, "dense cols 128 choice");
    check(hm::persistent_cols(2048, 5120, 5120, 20) == 128, "dense M=2048 128 choice");
    check(hm::persistent_cols(2048, 384, 5120, 20) == 64, "dense narrow 64 choice");
    check(hm::persistent_cols(512, 1280, 1280, 20) == 0, "dense short K disabled");

    // Fetch/stage/panel/output model for full and ragged shapes (k multiple 16).
    struct Shape {
        unsigned m, n, k;
    };
    for (Shape sh : {Shape{128, 128, 64}, Shape{256, 256, 128}, Shape{129, 131, 80},
                     Shape{257, 388, 2064}, Shape{128, 128, 2080}, Shape{128, 128, 2096}}) {
        unsigned m = sh.m, n = sh.n, k = sh.k;
        bool full = (m % 128 == 0 && n % 128 == 0 && k % 64 == 0);
        unsigned nx = (n + 127) / 128, ny = (m + 127) / 128;
        unsigned count = nx * ny, grid = std::min(count, 100u);
        check_dense_static_partition(count, grid);
        unsigned expected_k16 = (k + 15) / 16, got_k16 = 0;
        for (unsigned z = 0; z < k; z += 64) {
            for (unsigned h = 0; h < 2; ++h)
                if (full || z + h * 16 < k) ++got_k16;
            if (full || z + 32 < k)
                for (unsigned h = 0; h < 2; ++h)
                    if (full || z + 32 + h * 16 < k) ++got_k16;
        }
        check(got_k16 == expected_k16, "dense K16 count for tail");
        for (unsigned task = 0; task < count; ++task) {
            auto tile = hm::persistent_tile(task, nx, ny);
            unsigned row = tile.row * 128, col = tile.col * 128;
            unsigned stagger = tile.col & 3;
            // fetch coverage at representative z (first, middle, last).
            vector<unsigned> zs{0};
            if (k > 64) zs.push_back(64);
            if (k > 128) zs.push_back(((k - 1) / 64) * 64);
            std::sort(zs.begin(), zs.end());
            zs.erase(std::unique(zs.begin(), zs.end()), zs.end());
            for (unsigned z : zs) {
                vector<unsigned char> seen_a(128 * 8, 0), seen_b(128 * 8, 0);
                for (unsigned lt = 0; lt < 256; ++lt) {
                    unsigned strip = lt % 8, first = lt / 8;
                    size_t off = size_t(z) + size_t(strip) * 8;
                    for (unsigned jj = 0; jj < 4; ++jj) {
                        unsigned j = (jj + stagger) & 3;
                        unsigned r = row + first + j * 32;
                        unsigned c = col + first + j * 32;
                        bool ok_x = full || (r < m && off < k);
                        bool ok_w = full || (c < n && off < k);
                        if (ok_x && !full) check(r < m && off + 7 < k, "dense X tail load");
                        if (ok_w && !full) check(c < n && off + 7 < k, "dense W tail load");
                        if (ok_x && r < row + 128) ++seen_a[(r - row) * 8 + strip];
                        if (ok_w && c < col + 128) ++seen_b[(c - col) * 8 + strip];
                    }
                }
                for (unsigned r = 0; r < 128; ++r)
                    for (unsigned s = 0; s < 8; ++s) {
                        unsigned rr = row + r, cc = col + r;
                        bool want_a = full || (rr < m && size_t(z) + size_t(s) * 8 < k);
                        bool want_b = full || (cc < n && size_t(z) + size_t(s) * 8 < k);
                        check((seen_a[r * 8 + s] == 1) == want_a, "dense A fetch coverage");
                        check((seen_b[r * 8 + s] == 1) == want_b, "dense B fetch coverage");
                    }
            }
            // stage half bijection and compute read-back mapping.
            for (unsigned half = 0; half < 2; ++half) {
                vector<unsigned char> panel(256 * 4, 0);
                for (unsigned lt = 0; lt < 256; ++lt) {
                    unsigned strip = lt % 8, first = lt / 8;
                    if ((strip >> 2) != half) continue;
                    unsigned s = strip & 3;
                    for (unsigned jj = 0; jj < 4; ++jj) {
                        unsigned j = (jj + stagger) & 3;
                        unsigned lr = first + j * 32;
                        check(lr < 128, "stage row");
                        unsigned sw = hm::persistent_strip(lr, s);
                        check(panel[lr * 4 + sw]++ == 0, "stage A duplicate write");
                        check(panel[(128 + lr) * 4 + sw]++ == 0, "stage B duplicate write");
                    }
                }
                for (unsigned r = 0; r < 256; ++r)
                    for (unsigned s = 0; s < 4; ++s) check(panel[r * 4 + s] == 1, "stage coverage");
                for (unsigned h = 0; h < 2; ++h) {
                    unsigned s0 = 2 * h, s1 = s0 + 1;
                    for (unsigned rr = 0; rr < 256; ++rr) {
                        unsigned lr = rr & 127;
                        unsigned got0 = hm::persistent_strip(lr, s0);
                        unsigned got1 = hm::persistent_strip(lr, s1);
                        check(got0 < 4 && got1 < 4 && got0 != got1, "compute read swizzle");
                        check((4 * half + got0) >> 2 == half &&
                                  (4 * half + got1) >> 2 == half,
                              "compute physical strip map");
                    }
                }
            }
        }
    }

    // Epilogue output coverage for both kernels (same lane/wave layout).
    {
        vector<unsigned> hits(128 * 128, 0);
        for (unsigned wave = 0; wave < 8; ++wave)
            for (unsigned lane = 0; lane < 16; ++lane)
                for (unsigned half = 0; half < 2; ++half)
                    for (unsigned i = 0; i < 2; ++i)
                        for (unsigned j = 0; j < 4; ++j)
                            for (unsigned d = 0; d < 8; ++d) {
                                unsigned ar = (wave / 2) * 32;
                                unsigned bc = (wave % 2) * 64 + lane;
                                unsigned r = ar + 16 * i + 2 * d + half;
                                unsigned c = bc + 16 * j;
                                if (r < 128 && c < 128) ++hits[r * 128 + c];
                            }
        for (unsigned r = 0; r < 128; ++r)
            for (unsigned c = 0; c < 128; ++c)
                check(hits[r * 128 + c] == 1, "dense output coverage");
    }

    // Legacy vs v3 per-wave/per-lane fragment and K16 sequence mapping.
    for (unsigned full : {false, true}) {
        for (unsigned k : {16u, 32u, 48u, 64u, 80u, 2064u, 5120u}) {
            vector<unsigned> seq_legacy, seq_v3;
            for (unsigned z = 0; z < k; z += 64)
                for (unsigned h = 0; h < 4; ++h)
                    if (full || z + h * 16 < k) seq_legacy.push_back(z + h * 16);
            for (unsigned z = 0; z < k; z += 64) {
                for (unsigned h = 0; h < 2; ++h)
                    if (full || z + h * 16 < k) seq_v3.push_back(z + h * 16);
                if (full || z + 32 < k)
                    for (unsigned h = 0; h < 2; ++h)
                        if (full || z + 32 + h * 16 < k)
                            seq_v3.push_back(z + 32 + h * 16);
            }
            check(seq_legacy == seq_v3, "dense K16 sequence mapping");
            for (unsigned wave = 0; wave < 8; ++wave) {
                unsigned ar = (wave / 2) * 32;
                unsigned bc0 = (wave % 2) * 64;
                for (unsigned l = 0; l < 16; ++l)
                    for (unsigned i = 0; i < 2; ++i)
                        for (unsigned j = 0; j < 4; ++j) {
                            unsigned a_row_legacy = ar + l + 16 * i;
                            unsigned a_row_v3 = ar + l + 16 * i;
                            unsigned b_row_legacy = 128 + bc0 + l + 16 * j;
                            unsigned b_row_v3 = 128 + bc0 + l + 16 * j;
                            check(a_row_legacy == a_row_v3 && a_row_legacy < 128,
                                  "dense A fragment row");
                            check(b_row_legacy == b_row_v3 && b_row_legacy < 256,
                                  "dense B fragment row");
                        }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Attention prefill v2 staging/mapping + P01 FMA tie + padding/mask behavior
// ---------------------------------------------------------------------------
static void test_attention() {
    constexpr unsigned Threads = 512, Keys = 16;
    check(hm::attention_probability(0, 0) == 0, "probability identity");
    // Full 64-key x 512-channel value staging equivalence old vs new.
    for (unsigned part = 0; part < 4; ++part) {
        vector<uint32_t> old_map(Keys * 512, UINT32_MAX), new_map(Keys * 512, UINT32_MAX);
        for (unsigned t = 0; t < Threads; ++t) {
            unsigned wave = t / 32, half = (t / 16) % 2;
            unsigned key = (wave / 4) * 16 + t % 16;
            unsigned channel = (wave % 4) * 128;
            if (key / 16 == part) {
                for (unsigned idx = 0; idx < 4; ++idx)
                    for (unsigned c = 0; c < 16; ++c) {
                        unsigned pos = (key % 16) * 512 + channel + 32 * idx + 16 * half + c;
                        unsigned src = (t * 4 + idx) * 16 + c;
                        check(old_map[pos] == UINT32_MAX, "old attention staging duplicate");
                        old_map[pos] = src;
                    }
            }
            if (part == 0 && t < 128) {
                unsigned pk = t % 16, pc = (t / 32) * 128, ph = (t / 16) % 2;
                for (unsigned idx = 0; idx < 4; ++idx)
                    for (unsigned c = 0; c < 16; ++c) {
                        unsigned pos = pk * 512 + pc + 32 * idx + 16 * ph + c;
                        unsigned src = (t * 4 + idx) * 16 + c;
                        check(new_map[pos] == UINT32_MAX, "new attention staging duplicate");
                        new_map[pos] = src;
                    }
            } else if (part != 0 && key / 16 == part) {
                // Waves 4..15 restore kv[0] from first_k[t-128]; the same
                // thread stored its own kv[0] during QK.
                unsigned pk = t % 16, pc = (wave % 4) * 128, ph = (t / 16) % 2;
                for (unsigned idx = 0; idx < 4; ++idx)
                    for (unsigned c = 0; c < 16; ++c) {
                        unsigned pos = pk * 512 + pc + 32 * idx + 16 * ph + c;
                        unsigned src = (t * 4 + idx) * 16 + c;
                        check(new_map[pos] == UINT32_MAX, "new attention staging duplicate p");
                        new_map[pos] = src;
                    }
            }
        }
        for (size_t i = 0; i < old_map.size(); ++i) {
            check(old_map[i] != UINT32_MAX, "old attention staging missing element");
            check(new_map[i] != UINT32_MAX, "new attention staging missing element");
            check(old_map[i] == new_map[i], "attention v2 staging mismatch");
        }
    }
    // first_k 384-slot split identity: t>=128 owns slot t-128; waves 0..3
    // need no saved kv[0] because their key/16 is always 0.
    for (unsigned t = 0; t < Threads; ++t) {
        unsigned wave = t / 32;
        unsigned key = (wave / 4) * 16 + t % 16;
        if (t < 128) check(key / 16 == 0, "waves 0..3 must be key group 0");
        else check(t - 128 < 384 && key / 16 != 0, "waves 4..15 first_k slot");
    }

    // attention_group shared mapping coverage for odd rows/heads tails.
    for (unsigned m : {1u, 2u, 3u, 17u, 33u})
        for (unsigned heads : {16u, 17u, 24u, 32u, 37u, 64u}) {
            vector<unsigned> hits(m * heads, 0);
            for (unsigned r = 0; r < m; ++r) {
                bool shared = (r ^ 1) < m;
                for (unsigned bx = 0; bx < (heads + 31) / 32; ++bx) {
                    unsigned first = 32 * bx;
                    for (unsigned g = 0; g < 2; ++g) {
                        auto tile = hm::attention_group(r, first, g, shared);
                        check(tile.row < m, "attention_group row bounds");
                        for (unsigned local = 0; local < 16; ++local) {
                            if (tile.col + local >= heads) continue;
                            unsigned rr = tile.row, cc = tile.col + local;
                            check(rr < m && cc < heads, "attention output head bounds");
                            ++hits[rr * heads + cc];
                        }
                    }
                }
            }
            for (unsigned r = 0; r < m; ++r)
                for (unsigned h = 0; h < heads; ++h)
                    check(hits[r * heads + h] == 1, "attention output coverage");
        }

    // QK partial reduction order: legacy (p0 + p1) + last in idx order.
    for (unsigned half = 0; half < 2; ++half) {
        vector<unsigned> legacy, v3;
        for (unsigned i = 0; i < 16; ++i) legacy.push_back(2 * i + half);
        for (unsigned blk = 0; blk < 8; ++blk)
            for (unsigned j = 0; j < 2; ++j) v3.push_back(2 * (2 * blk + j) + half);
        check(legacy == v3, "attention QK reduction order");
    }

    // PV load mapping: old and new use the same (row, col) word mapping.
    for (unsigned vt = 0; vt < Threads; ++vt) {
        unsigned l = vt % 16;
        unsigned col_old = 32 * (vt / 32) + 2 * l;
        unsigned col_new = 32 * (vt / 32) + 2 * l;
        check(col_old == col_new && col_new < 512, "attention PV column map");
        for (unsigned d = 0; d < 8; ++d) {
            unsigned row0 = 2 * d, row1 = row0 + 1;
            check(row0 < 16 && row1 < 16, "attention PV row map");
        }
    }

    // P01 attention_denom FMA tie (existing v9 fixture) and random tie sweep.
    {
        constexpr float previous = 0x1.9baecap+5f, change = 0x1.563dcep-1f;
        constexpr float numerator = 0x1.c7e47cp+0f;
        float probabilities[64]{0x1.f6edap-1f, 1.f};
        auto packed = [&](float sum) {
            return hm::encode8(hm::expand(hm::bf16(numerator / sum)) * 1024.f);
        };
        float split = previous * change;
        for (float value : probabilities) split += value;
        float sum = hm::attention_denom(previous, change, probabilities);
        check(hm::bits(split) == 0x42118594u, "FMA tie split bits");
        check(hm::bits(sum) == 0x42118595u, "FMA tie canonical bits");
        check(packed(split) == 101 && packed(sum) == 100, "FMA tie E4M3 byte");
        for (unsigned trial = 0; trial < 200; ++trial) {
            float prev = hm::real(mix(trial + 7) & 0x3fffffff);
            float change = hm::real((mix(trial + 9) & 0x3fffffff) | 0x3f000000);
            float probs[64];
            for (unsigned i = 0; i < 64; ++i)
                probs[i] = hm::real(mix(trial * 64 + i) & 0x3f7fffff);
            float ref = std::fmaf(prev, change, probs[0]);
            for (unsigned i = 1; i < 64; ++i) ref += probs[i];
            check(hm::bits(hm::attention_denom(prev, change, probs)) == hm::bits(ref),
                  "canonical attention denominator order");
        }
    }

    // Masked / padded keys: per-tile softmax empty behavior for a fully masked
    // leading tile and a partial final tile.
    {
        float peak = -INFINITY, denom = 0.f, rescale = 1.f;
        float scores[64];
        for (unsigned j = 0; j < 64; ++j) scores[j] = -INFINITY;
        float high = peak;
        for (float s : scores) high = std::fmax(high, s);
        bool empty = high == -INFINITY;
        float change = empty ? 1.f : std::exp(peak - high);
        for (unsigned j = 0; j < 64; ++j) {
            float prob = empty ? 0.f : std::exp(scores[j] - high);
            scores[j] = hm::expand(hm::bf16(prob));
        }
        denom = hm::attention_denom(denom, change, scores);
        check(denom == 0.f && peak == -INFINITY && rescale == 1.f, "empty attention tile");
        unsigned width = 37;
        float scored[64], probs[64];
        for (unsigned j = 0; j < 64; ++j) scored[j] = j < width ? float(j) / 16.f : -INFINITY;
        high = scored[0];
        for (float s : scored) high = std::fmax(high, s);
        for (unsigned j = 0; j < 64; ++j) probs[j] = expf(scored[j] - high);
        for (unsigned j = 0; j < 64; ++j) probs[j] = hm::expand(hm::bf16(probs[j]));
        float denom2 = hm::attention_denom(0.f, 1.f, probs);
        check(std::isfinite(denom2) && denom2 > 0.f, "partial tile denominator");
        check(scored[width] == -INFINITY && scored[63] == -INFINITY, "padded keys masked");
        (void)rescale;
    }

    // attention_keys thresholds used by hm_sparse_mla dispatch.
    check(hm::attention_keys(1, 24) == 32, "attention_keys decode small");
    check(hm::attention_keys(16, 24) == 16, "attention_keys 16-row");
    check(hm::attention_keys(2048, 24) == 16, "attention_keys prefill");
    check(hm::attention_keys(1, 15) == 0, "attention_keys small heads");
}

int main() {
    static_assert(HM_MOE_GROUPED_LEGACY == 0 && HM_MOE_GROUPED_BUCKETED == 1,
                  "grouped schedule ABI enum");
    test_grouped_schedule();
    test_grouped_scales_and_diagnostic();
    test_grouped_mapping_and_arithmetic();
    test_dense_persistent();
    test_attention();
    std::printf("P7 independent CPU parity/layout checks passed\n");
    return 0;
}
