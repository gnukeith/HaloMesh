// Q02 CPU source-bound checks for the expert-stationary chain patch.
//
// Binds to the real shipped headers (patched grouped.hpp / selection.hpp /
// formats.hpp) and drives the real hm::expert_rows, hm::expert_tile,
// hm::chain_head, hm::chain_length, hm::tile_limit, hm::tile_capacity and
// hm::valid_span. The kernel loop nest itself is emulated below in two
// arrangements that mirror linear.hip before and after the patch.
//
// No device, no network, no weights. Every number printed is a logical count.
#include <algorithm>
#include <array>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "formats.hpp"
#include "grouped.hpp"
#include "selection.hpp"

namespace {
using hm::ExpertTile;

constexpr unsigned kHidden = 5120, kLocalInter = 768, kExperts = 384, kTopK = 6;
constexpr unsigned kGroupedMin = 65, kGroupedChunk = 4096, kDedupChunk = 64;
constexpr uint64_t kRoutedBundle = 6266880;  // 3 * mxfp4[768,5120]
constexpr uint64_t kSharedBundle = 11808000; // 3 * fp8[768,5120]

int failures = 0;
void expect(bool ok, const char *what) {
    if (!ok) { std::printf("  FAIL %s\n", what); ++failures; }
}

// ------------------------------------------------------------------ rng
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 0x1234567ull) {}
    uint64_t next() {
        s += 0x9E3779B97F4A7C15ull;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    uint32_t below(uint32_t n) { return uint32_t(next() % n); }
    double unit() { return double(next() >> 11) / 9007199254740992.0; }
};

using Route = std::array<unsigned, kTopK>;

std::vector<Route> gen_routes(unsigned rows, const std::string &mode, uint64_t seed,
                              unsigned experts = kExperts) {
    Rng rng(seed);
    std::vector<Route> out(rows);
    std::vector<double> zipf;
    if (mode == "zipf") {
        zipf.resize(experts);
        double total = 0;
        for (unsigned i = 0; i < experts; ++i) { zipf[i] = 1.0 / std::pow(double(i + 1), 1.1); total += zipf[i]; }
        for (auto &v : zipf) v /= total;
    }
    unsigned base[kTopK];
    if (mode == "skew")
        for (unsigned i = 0; i < kTopK; ++i) base[i] = i;
    for (unsigned r = 0; r < rows; ++r) {
        for (unsigned i = 0; i < kTopK; ++i) {
            unsigned c;
            if (mode == "skew") c = base[i];
            else if (mode == "zipf") {
                double u = rng.unit(), acc = 0;
                c = experts - 1;
                for (unsigned e = 0; e < experts; ++e) { acc += zipf[e]; if (u <= acc) { c = e; break; } }
            } else c = rng.below(experts);
            bool dup = false;
            for (unsigned j = 0; j < i; ++j) dup |= out[r][j] == c;
            if (dup) {
                for (unsigned e = 0; e < experts && dup; ++e) {
                    bool used = false;
                    for (unsigned j = 0; j < i; ++j) used |= out[r][j] == e;
                    if (!used) { c = e; dup = false; }
                }
            }
            out[r][i] = c;
        }
    }
    return out;
}

// Exact per-expert job counts, so every tail shape is present by construction.
std::vector<Route> shaped_routes(unsigned rows, unsigned experts, unsigned tile_rows) {
    std::vector<unsigned> want(experts, 0);
    const unsigned shapes[] = {tile_rows + 1, 2 * tile_rows, 2 * tile_rows + 1, 3 * tile_rows,
                               1, tile_rows, tile_rows - 1, 1};
    for (unsigned i = 0; i < experts; ++i) want[i] = shapes[i % 8];
    std::vector<Route> out;
    unsigned cursor = 0;
    while (out.size() < rows) {
        Route r{};
        for (unsigned s = 0; s < kTopK; ++s) {
            bool used = true;
            while (used) {
                cursor = (cursor + 1) % experts;
                used = !want[cursor];
                for (unsigned j = 0; j < s && !used; ++j) used |= r[j] == cursor;
            }
            r[s] = cursor;
            --want[cursor];
        }
        out.push_back(r);
    }
    return out;
}

// ------------------------------------------------------------------ CSR
struct Csr {
    unsigned m = 0, experts = 0, rows = 0;
    std::vector<unsigned> offsets, jobs;
    std::vector<ExpertTile> tiles;
};

// Mirrors hm_moe_route_topk6_fp32 + grouped_schedule: ascending expert id,
// jobs are a permutation of the flattened route slots, tiles in expert order.
Csr build_csr(const std::vector<Route> &routes, unsigned m, unsigned experts, unsigned chain) {
    Csr c;
    c.m = m; c.experts = experts; c.rows = hm::expert_rows(m, experts);
    c.offsets.assign(experts + 1, 0);
    for (unsigned i = 0; i < m; ++i)
        for (unsigned s = 0; s < kTopK; ++s) c.offsets[routes[i][s] + 1]++;
    for (unsigned e = 0; e < experts; ++e) c.offsets[e + 1] += c.offsets[e];
    c.jobs.assign(size_t(m) * kTopK, 0);
    std::vector<unsigned> cursor(c.offsets.begin(), c.offsets.end() - 1);
    for (unsigned i = 0; i < m; ++i)
        for (unsigned s = 0; s < kTopK; ++s) c.jobs[cursor[routes[i][s]]++] = i * kTopK + s;
    unsigned at = 0;
    for (unsigned e = 0; e < experts; ++e) {
        const unsigned begin = c.offsets[e], end = c.offsets[e + 1];
        const unsigned first = at;
        for (unsigned offset = 0, pos = begin; pos < end; pos += c.rows, ++offset) {
            ExpertTile t = hm::expert_tile(e, pos, end, c.rows);
            t.head = hm::chain_head(first, offset, chain);
            c.tiles.push_back(t);
            ++at;
        }
    }
    return c;
}

struct ChainStats { unsigned heads = 0, max_len = 0; std::vector<unsigned> covered; };

ChainStats check_chains(const Csr &c, unsigned chain) {
    ChainStats st;
    const unsigned count = unsigned(c.tiles.size());
    st.covered.assign(count, 0);
    for (unsigned i = 0; i < count; ++i) {
        if (c.tiles[i].head != i) continue;
        ++st.heads;
        const unsigned len = hm::chain_length(c.tiles.data(), count, i, chain);
        st.max_len = std::max(st.max_len, len);
        for (unsigned t = 0; t < len; ++t) {
            const unsigned at = i + t;
            expect(at < count, "chain runs past the tile count");
            if (at >= count) break;
            expect(c.tiles[at].id == c.tiles[i].id, "chain crosses an expert");
            expect(c.tiles[at].head == i, "tile claimed by a foreign chain head");
            ++st.covered[at];
        }
    }
    for (unsigned i = 0; i < count; ++i)
        expect(st.covered[i] == 1, "tile not served exactly once");
    expect(count <= hm::tile_capacity(c.m, c.experts), "tiles exceed capacity");
    expect(st.heads <= hm::tile_limit(c.m, c.experts), "chain heads exceed grid.y bound");
    return st;
}

uint64_t shared_panels(unsigned m, unsigned rows, unsigned chain) {
    const unsigned tiles = (m + rows - 1) / rows;
    return (tiles + chain - 1) / chain;
}

// --------------------------------------------------------------- emulation
// Models one CTA of grouped_tile at the granularity that the patch changes:
// when the weight panel is fetched from global memory, when it is staged into
// LDS, and in which order each (row, column) accumulator receives its K32
// contributions. The WMMA lane mapping is not modelled; both arms use the
// same per-element order, so the differential is unaffected.
struct Emu {
    unsigned m = 0, k = 0, hidden = 0, experts = 0, rows = 0, bn = 64, depth = 4;
    bool first = true, shared = false;
    std::vector<float> x, mid, out, routes;
    std::vector<float> w[2];   // [n][k] per projection
    std::vector<float> sw[2];  // [n][blocks]
    uint64_t fetches = 0, stagings = 0, barriers = 0, wrong_panel = 0, wrong_act = 0;
    // staging buffers
    std::vector<float> next_w, lds_w, next_a, lds_a;
    unsigned next_w_z = 0xffffffffu, lds_w_z = 0xffffffffu;
    unsigned next_a_tile = 0xffffffffu, next_a_z = 0xffffffffu;
    unsigned lds_a_tile = 0xffffffffu, lds_a_z = 0xffffffffu;
};

float finish_hidden(float gate, float up, float route) {
    if (!std::isfinite(hm::expand(hm::bf16(gate))) || !std::isfinite(hm::expand(hm::bf16(up))))
        return std::nanf("");
    return hm::expand(hm::bf16(hm::projected_swiglu(gate, up) * route));
}

void fetch_panel(Emu &e, unsigned z, unsigned start, unsigned n, unsigned blocks) {
    const unsigned width = e.bn;
    for (unsigned q = 0; q < (e.first ? 2u : 1u); ++q) {
        for (unsigned c = 0; c < width; ++c) {
            for (unsigned b = 0; b < e.depth; ++b) {
                const unsigned blk = z + b;
                for (unsigned j = 0; j < 32; ++j) {
                    float v = 0.f;
                    if (start + c < n && blk < blocks) v = e.w[q][size_t(start + c) * e.k + blk * 32 + j];
                    e.next_w[((q * width + c) * e.depth + b) * 32 + j] = v;
                }
            }
        }
    }
    e.next_w_z = z;
    ++e.fetches;
}

void stage_weights(Emu &e, unsigned z) {
    e.lds_w = e.next_w;
    e.lds_w_z = e.next_w_z;
    if (e.lds_w_z != z) ++e.wrong_panel;
    ++e.stagings;
}

void load_activations(Emu &e, const Csr &c, const ExpertTile &tile, unsigned z, unsigned row) {
    const unsigned blocks = (e.first ? e.k : e.hidden) / 32;
    size_t src = tile.begin + row;
    if (e.first && !e.shared) { if (row < tile.rows) src = c.jobs[src] / kTopK; }
    else if (!e.first && e.shared) src += 6 * e.m;
    for (unsigned b = 0; b < e.depth; ++b) {
        const bool valid = row < tile.rows && z + b < blocks;
        for (unsigned j = 0; j < 32; ++j)
            e.next_a[b * 32 + j] = valid ? e.x[src * (e.first ? e.k : e.hidden) + (z + b) * 32 + j] : 0.f;
    }
    e.next_a_tile = tile.begin;
    e.next_a_z = z;
}

void stage_activations(Emu &e, const ExpertTile &tile, unsigned z) {
    e.lds_a = e.next_a;
    e.lds_a_tile = e.next_a_tile;
    e.lds_a_z = e.next_a_z;
    if (e.lds_a_tile != tile.begin || e.lds_a_z != z) ++e.wrong_act;
}

void compute(Emu &e, const ExpertTile &tile, unsigned z, unsigned start, unsigned n,
             unsigned blocks, std::vector<float> &acc) {
    const unsigned width = e.bn;
    for (unsigned r = 0; r < tile.rows; ++r) {
        for (unsigned c = 0; c < width; ++c) {
            const unsigned col = start + c;
            if (col >= n) continue;
            for (unsigned q = 0; q < (e.first ? 2u : 1u); ++q) {
                float total = acc[((size_t(q) * width + c))];
                for (unsigned b = 0; b < e.depth; ++b) {
                    const unsigned blk = z + b;
                    if (blk >= blocks) break;
                    float part = 0.f;
                    for (unsigned j = 0; j < 32; ++j) {
                        const float a = e.lds_a[b * 32 + j];
                        const float wv = e.lds_w[((q * width + c) * e.depth + b) * 32 + j];
                        part = std::fmaf(a, wv, part);
                    }
                    if (!e.shared) part = std::rintf(part);
                    const float scaled = part * 1.0f; // activation scale folded into x
                    total = std::fmaf(scaled, e.sw[q][size_t(col) * blocks + blk], total);
                }
                acc[((size_t(q) * width + c))] = total;
            }
        }
    }
}

void epilogue(Emu &e, const Csr &c, const ExpertTile &tile, unsigned start, unsigned n,
              const std::vector<float> &acc) {
    const unsigned width = e.bn;
    for (unsigned r = 0; r < tile.rows; ++r) {
        const unsigned pos = tile.begin + r;
        const unsigned job = c.jobs[pos];
        for (unsigned cidx = 0; cidx < width; ++cidx) {
            const unsigned col = start + cidx;
            if (col >= n) continue;
            if (e.first) {
                const float route = e.shared ? 1.f : e.routes[job];
                const float v = finish_hidden(acc[cidx], acc[width + cidx], route);
                e.mid[size_t(pos) * e.hidden + col] = v;
            } else {
                const size_t base = e.shared ? size_t(pos) * e.k : size_t(job) * e.k;
                e.out[base + col] = acc[cidx];
            }
        }
    }
}

// The shipped nest: one tile per CTA, one panel fetch per (tile, K step).
void cta_original(Emu &e, const Csr &c, const ExpertTile &tile, unsigned start) {
    const unsigned n = e.first ? e.hidden : e.k;
    const unsigned blocks = (e.first ? e.k : e.hidden) / 32;
    std::vector<float> acc(size_t(e.first ? 2u : 1u) * e.bn, 0.f);
    fetch_panel(e, 0, start, n, blocks);
    for (unsigned z = 0; z < blocks; z += e.depth) {
        load_activations(e, c, tile, z, 0);
        if (z) ++e.barriers;
        stage_weights(e, z);
        stage_activations(e, tile, z);
        ++e.barriers;
        if (z + e.depth < blocks) fetch_panel(e, z + e.depth, start, n, blocks);
        compute(e, tile, z, start, n, blocks, acc);
    }
    epilogue(e, c, tile, start, n, acc);
}

// The patched nest: one panel fetch per K step for the whole chain.
void cta_chained(Emu &e, const Csr &c, const ExpertTile *tiles, unsigned length, unsigned start) {
    const unsigned n = e.first ? e.hidden : e.k;
    const unsigned blocks = (e.first ? e.k : e.hidden) / 32;
    std::vector<std::vector<float>> acc(length,
                                        std::vector<float>(size_t(e.first ? 2u : 1u) * e.bn, 0.f));
    fetch_panel(e, 0, start, n, blocks);
    for (unsigned z = 0; z < blocks; z += e.depth)
        for (unsigned t = 0; t < length; ++t) {
            load_activations(e, c, tiles[t], z, 0);
            if (z || t) ++e.barriers;
            stage_weights(e, z);
            stage_activations(e, tiles[t], z);
            ++e.barriers;
#ifdef Q02_MUTANT_FETCH_FIRST
            if (t == 0 && z + e.depth < blocks) fetch_panel(e, z + e.depth, start, n, blocks);
#else
            if (t + 1 == length && z + e.depth < blocks) fetch_panel(e, z + e.depth, start, n, blocks);
#endif
            compute(e, tiles[t], z, start, n, blocks, acc[t]);
        }
    for (unsigned t = 0; t < length; ++t) {
        if (t) ++e.barriers;
        epilogue(e, c, tiles[t], start, n, acc[t]);
    }
}

bool run_differential(unsigned m, unsigned experts, unsigned chain, unsigned k, unsigned hidden,
                      const std::vector<Route> &routes, unsigned max_experts, bool first,
                      const char *label) {
    const Csr c = build_csr(routes, m, experts, chain);
    Emu a, b;
    for (Emu *e : {&a, &b}) {
        e->m = m; e->k = k; e->hidden = hidden; e->experts = experts; e->rows = c.rows;
        e->first = first; e->shared = false; e->bn = 64; e->depth = 4;
        const size_t in_rows = first ? size_t(m) : size_t(m) * kTopK;
        const size_t in_width = first ? k : hidden;
        e->x.assign(in_rows * in_width, 0.f);
        e->mid.assign(size_t(m) * kTopK * hidden, -7.f);
        e->out.assign(size_t(m) * kTopK * k, -7.f);
        e->routes.assign(size_t(m) * kTopK, 0.5f);
        Rng rng(4242);
        for (auto &v : e->x) v = float(rng.unit() * 2.0 - 1.0);
        for (unsigned q = 0; q < 2; ++q) {
            e->w[q].assign(size_t(hidden) * k, 0.f);
            e->sw[q].assign(size_t(hidden) * (k / 32), 1.f);
            for (auto &v : e->w[q]) v = float(rng.unit() * 2.0 - 1.0);
            for (auto &v : e->sw[q]) v = 0.5f + float(rng.unit());
        }
        e->next_w.assign(size_t(2) * e->bn * e->depth * 32, 0.f);
        e->lds_w.assign(e->next_w.size(), 0.f);
        e->next_a.assign(size_t(e->depth) * 32, 0.f);
        e->lds_a.assign(e->next_a.size(), 0.f);
    }
    // original: one CTA per tile
    for (const auto &t : c.tiles)
        if (t.id < max_experts) cta_original(a, c, t, 0);
    // patched: one CTA per chain head
    for (unsigned i = 0; i < c.tiles.size(); ++i) {
        if (c.tiles[i].head != i || c.tiles[i].id >= max_experts) continue;
        const unsigned len = hm::chain_length(c.tiles.data(), unsigned(c.tiles.size()), i, chain);
        cta_chained(b, c, c.tiles.data() + i, len, 0);
    }
    const bool same_mid = std::memcmp(a.mid.data(), b.mid.data(), a.mid.size() * sizeof(float)) == 0;
    const bool same_out = std::memcmp(a.out.data(), b.out.data(), a.out.size() * sizeof(float)) == 0;
    const bool same = first ? same_mid : same_out;
    std::printf("  %-28s %-5s m=%-5u chain=%u tiles=%-5zu heads=%-5u fetches %" PRIu64 " -> %" PRIu64
                "  barriers %" PRIu64 " -> %" PRIu64 "  %s\n",
                label, first ? "w13" : "w2", m, chain, c.tiles.size(), check_chains(c, chain).heads,
                a.fetches, b.fetches, a.barriers, b.barriers, same ? "bit-equal" : "DIFFER");
    expect(same, "projection output changed");
    expect(b.wrong_panel == 0, "a chained tile staged a panel from another K step");
    expect(b.wrong_act == 0, "a chained tile staged activations from another tile");
    // A fetch only disappears when an expert actually spans several tiles.
    const ChainStats st = check_chains(c, chain);
    expect(b.fetches < a.fetches || chain == 1 || st.heads == c.tiles.size(),
           "chaining did not remove a fetch although tiles were paired");
    return same;
}

// ------------------------------------------------- real-geometry accounting
// Mirrors the shipped struct layouts (common.hpp:78-99 BfTile, linear.hip
// 410-432 Tile/CompactTile, linear.hip:1630-1638 ActTile and the LDS arrays).
struct Shape {
    const char *name;
    unsigned rows, bn, projections, columns, planes, depth, loaders;
};
unsigned act_tile_bytes(unsigned rows, bool padded) {
    return 64 * rows + 4 * rows + (padded ? 32u : 4u); // BfTile + scale[2][Rows/2] + padding
}
unsigned weight_tile_bytes(unsigned bn, bool padded) {
    return 64 * bn + 4 * bn + (padded ? 32u : 0u);
}
void report_shapes() {
    std::printf("\n== LDS and accumulator state per instantiation (derived from source) ==\n");
    std::printf("  %-26s %5s %4s %4s %5s %9s %9s %8s %8s\n", "instantiation", "rows", "bn",
                "proj", "cols", "LDS B", "LDS KiB", "acc VGPR", "chain+");
    const Shape shapes[] = {
        {"routed w13 Rows=64", 64, 64, 2, 2, 1, 4, 4},
        {"routed w2  Rows=64", 64, 64, 1, 2, 1, 4, 4},
        {"routed w13 Rows=32", 32, 64, 2, 1, 2, 4, 4},
        {"routed w2  Rows=32", 32, 128, 1, 2, 1, 4, 4},
        {"routed w13 Rows=16", 16, 64, 2, 1, 2, 4, 4},
        {"shared w13 Rows=64", 64, 64, 2, 2, 2, 4, 4},
        {"shared w2  Rows=64", 64, 64, 1, 2, 1, 4, 4},
    };
    for (const auto &s : shapes) {
        const unsigned lds = s.depth * act_tile_bytes(s.rows, true) +
                             s.planes * s.depth * weight_tile_bytes(s.bn, true);
        const unsigned acc = s.projections * s.columns * 8;
        std::printf("  %-26s %5u %4u %4u %5u %9u %9.2f %8u %8u\n", s.name, s.rows, s.bn,
                    s.projections, s.columns, lds, lds / 1024.0, acc, acc);
    }
    std::printf("  two-activation-tile variant would add depth*ActTile = %u B to the routed\n"
                "  Rows=64 case, moving it from 3 resident groups to 2 on a 128 KiB WGP.\n",
                4 * act_tile_bytes(64, true));
}

// Barrier counts come from the two nests in this file, not a second model:
// shipped = one CTA per tile, chained = one CTA per chain of tiles.
unsigned barriers_separate(unsigned steps, unsigned len) { return len * (2 * steps - 1); }
unsigned barriers_chained(unsigned steps, unsigned len) {
    unsigned b = 0;
    for (unsigned z = 0; z < steps; ++z)
        for (unsigned t = 0; t < len; ++t) { if (z || t) ++b; ++b; }
    for (unsigned t = 0; t < len; ++t) if (t) ++b;
    return b;
}

void report_geometry(unsigned m, unsigned experts, unsigned chain,
                     const std::vector<Route> &routes) {
    const Csr c = build_csr(routes, m, experts, chain);
    const unsigned depth = 4;
    const unsigned z13 = (kHidden / 32 + depth - 1) / depth;   // 40 K steps
    const unsigned z2 = (kLocalInter / 32 + depth - 1) / depth; // 6 K steps
    unsigned paired = 0;
    for (unsigned i = 0; i < c.tiles.size(); ++i)
        if (c.tiles[i].head == i && hm::chain_length(c.tiles.data(), unsigned(c.tiles.size()), i, chain) > 1)
            ++paired;
    std::printf("  m=%-5u rows=%-3u tiles=%-5zu heads=%-5u paired_heads=%-4u  w13 fetch/tile=%u "
                "chained=%u  w2 fetch/tile=%u chained=%u  extra barriers/chain=%d\n",
                m, c.rows, c.tiles.size(), check_chains(c, chain).heads, paired, z13, z13, z2, z2,
                chain > 1 ? 2 * (chain - 1) : 0);
    if (chain > 1) {
        const unsigned sep13 = barriers_separate(z13, chain), ch13 = barriers_chained(z13, chain);
        std::printf("        w13 barriers over %u tiles: separate=%u chained=%u (%+.1f%%)  "
                    "w2: separate=%u chained=%u\n",
                    chain, sep13, ch13, 100.0 * (double(ch13) / double(sep13) - 1.0),
                    barriers_separate(z2, chain), barriers_chained(z2, chain));
    }
}

// ----------------------------------------------------------- dispatch model
struct Region {
    std::string path;
    unsigned m = 0, rows = 0, chain = 1, tiles = 0, heads = 0;
    uint64_t routed_panels = 0, shared_panels = 0;
    uint64_t bytes() const { return routed_panels * kRoutedBundle + shared_panels * kSharedBundle; }
};

// forward.cpp:1500-1631 + runtime_internal.hpp:1938-1950 for a mixed step.
std::vector<Region> mixed_step(unsigned prefill_rows, unsigned decode_sessions, unsigned chain,
                               const std::vector<Route> &routes, unsigned experts) {
    std::vector<Region> out;
    if (prefill_rows >= kGroupedMin) {
        for (unsigned r0 = 0; r0 < prefill_rows; r0 += kGroupedChunk) {
            const unsigned cnt = std::min(kGroupedChunk, prefill_rows - r0);
            const Csr c = build_csr(routes, cnt, experts, chain);
            Region g;
            g.path = "grouped"; g.m = cnt; g.rows = c.rows; g.chain = chain;
            g.tiles = unsigned(c.tiles.size());
            g.heads = check_chains(c, chain).heads;
            g.routed_panels = g.heads;
            g.shared_panels = shared_panels(cnt, 64, chain);
            out.push_back(g);
        }
    }
    if (decode_sessions) {
        Region d;
        d.path = "dedup"; d.m = decode_sessions; d.rows = kDedupChunk; d.chain = 1;
        unsigned distinct = 0;
        std::vector<char> seen(experts, 0);
        for (unsigned i = 0; i < decode_sessions; ++i)
            for (unsigned s = 0; s < kTopK; ++s)
                if (!seen[routes[prefill_rows + i][s]]) { seen[routes[prefill_rows + i][s]] = 1; ++distinct; }
        d.routed_panels = distinct;
        d.shared_panels = 1;
        out.push_back(d);
    }
    return out;
}

void report_regions(const char *label, unsigned prefill, unsigned decode, unsigned chain,
                    const std::vector<Route> &routes, unsigned experts) {
    std::printf("  %-22s prefill=%-5u decode=%u chain=%u\n", label, prefill, decode, chain);
    for (const auto &r : mixed_step(prefill, decode, chain, routes, experts))
        std::printf("      %-8s m=%-5u tile_rows=%-3u tiles=%-5u heads=%-5u routed_panels=%-5" PRIu64
                    " shared_panels=%-4" PRIu64 " bytes=%8.2f MiB\n",
                    r.path.c_str(), r.m, r.rows, r.tiles, r.heads, r.routed_panels, r.shared_panels,
                    double(r.bytes()) / 1048576.0);
}

} // namespace

int main(int argc, char **argv) {
    const bool quick = argc > 1 && std::string(argv[1]) == "quick";
    std::printf("Q02 expert-stationary chain checks (CPU, source-bound)\n");

    std::printf("\n== chain structure over the shapes the dispatcher can produce ==\n");
    for (unsigned m : {65u, 66u, 72u, 128u, 1024u, 1025u, 2047u, 2048u, 2049u, 4095u, 4096u}) {
        for (const char *mode : {"uniform", "zipf", "skew"}) {
            const auto routes = gen_routes(m, mode, 7 + m);
            for (unsigned chain : {1u, 2u, 3u, 4u}) {
                const Csr c = build_csr(routes, m, kExperts, chain);
                const ChainStats st = check_chains(c, chain);
                if (st.max_len > chain) { std::printf("  FAIL chain longer than its bound\n"); ++failures; }
            }
        }
        const auto shaped = shaped_routes(m, kExperts, hm::expert_rows(m, kExperts));
        for (unsigned chain : {1u, 2u, 3u}) {
            const Csr c = build_csr(shaped, m, kExperts, chain);
            check_chains(c, chain);
        }
    }
    std::printf("  structure checks done, failures=%d\n", failures);

    std::printf("\n== differential: shipped nest vs chained nest (bitwise) ==\n");
    for (unsigned m : {65u, 128u, 1025u, 2049u}) {
        const auto routes = gen_routes(m, "uniform", 11 + m);
        run_differential(m, kExperts, 2, 256, 128, routes, kExperts, true, "uniform");
        run_differential(m, kExperts, 2, 256, 128, routes, kExperts, false, "uniform");
        const auto shaped = shaped_routes(m, kExperts, hm::expert_rows(m, kExperts));
        run_differential(m, kExperts, 2, 256, 128, shaped, 48, true, "shaped tails");
        run_differential(m, kExperts, 2, 256, 128, shaped, 48, false, "shaped tails");
    }
    if (!quick) {
        const auto routes = gen_routes(4096, "uniform", 4096);
        run_differential(4096, kExperts, 2, 256, 128, routes, 48, true, "4096-row chunk (48 exp)");
        run_differential(4096, kExperts, 2, 256, 128, routes, 48, false, "4096-row chunk (48 exp)");
        const auto zipf = gen_routes(4096, "zipf", 4096);
        run_differential(4096, kExperts, 2, 256, 128, zipf, 48, true, "4096-row zipf (48 exp)");
        run_differential(4096, kExperts, 2, 256, 128, zipf, 48, false, "4096-row zipf (48 exp)");
    }

    std::printf("\n== real geometry: fetch and barrier cost per tile and per chain ==\n");
    for (unsigned m : {65u, 128u, 1024u, 2048u, 4096u}) {
        const auto routes = gen_routes(m, "uniform", 3 + m);
        report_geometry(m, kExperts, 1, routes);
        report_geometry(m, kExperts, 2, routes);
    }
    report_shapes();

    std::printf("\n== dispatched regions and logical weight traffic, one mixed step ==\n");
    {
        const auto routes = gen_routes(4096 + 8, "uniform", 5);
        report_regions("cold 4096 prefill", 4096, 8, 1, routes, kExperts);
        report_regions("cold 4096 prefill", 4096, 8, 2, routes, kExperts);
        const auto r2 = gen_routes(2048 + 8, "uniform", 6);
        report_regions("2048 prefill", 2048, 8, 1, r2, kExperts);
        report_regions("2048 prefill", 2048, 8, 2, r2, kExperts);
        const auto r3 = gen_routes(128 + 8, "uniform", 8);
        report_regions("128 prefill", 128, 8, 1, r3, kExperts);
report_regions("128 prefill", 128, 8, 2, r3, kExperts);
        const auto r4 = gen_routes(1024 + 8, "uniform", 9);
        report_regions("1024 prefill", 1024, 8, 1, r4, kExperts);
        report_regions("1024 prefill", 1024, 8, 2, r4, kExperts);
    }

    std::printf("\nfailures=%d\n", failures);
    return failures ? 1 : 0;
}
