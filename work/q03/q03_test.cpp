// Q03 CPU checks for the statically indexed chain delta against
// pinned/q02/candidate.
//
// Three arms are compared bitwise on one emulated CTA per tile / chain head:
//   original - the shipped pre-q02 nest, one fetch per (tile, K step)
//   q02      - the q02 candidate nest, runtime chain loop
//   q03      - the delta nest, chain entries visited through a compile-time
//              template index, exactly as work/q03/q03.patch writes it
// plus source controls on hip/linear.hip and an LDS alias / lifetime probe.
//
// No device, no network, no weights. Every number printed is a logical count.
#include <algorithm>
#include <array>
#include <cctype>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "formats.hpp"
#include "grouped.hpp"
#include "selection.hpp"

namespace {
using hm::ExpertTile;

constexpr unsigned kExperts = 384, kTopK = 6;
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
    if (mode == "skew") for (unsigned i = 0; i < kTopK; ++i) base[i] = i;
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
            if (dup)
                for (unsigned e = 0; e < experts && dup; ++e) {
                    bool used = false;
                    for (unsigned j = 0; j < i; ++j) used |= out[r][j] == e;
                    if (!used) { c = e; dup = false; }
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

// --------------------------------------------------- LDS alias / lifetime
// Each staging buffer records who last wrote it and who has read it since the
// last barrier. A write landing while a foreign owner still has an unretired
// read is a lifetime violation; reading a buffer owned by another
// (tile, K step) is an alias violation.
struct Lds {
    std::string name;
    long owner = -1;
    std::set<long> readers;
};
struct Probe {
    uint64_t alias = 0, lifetime = 0;
    std::string first;
    void write(Lds &b, long who) {
        for (long r : b.readers)
            if (r != who) {
                if (!lifetime++)
                    first = b.name + " overwritten by " + std::to_string(who) +
                            " while " + std::to_string(r) + " still reads";
                break;
            }
        b.owner = who;
    }
    void read(Lds &b, long who) {
        if (b.owner != who && !alias++)
            first = b.name + " read by " + std::to_string(who) + " but owned by " +
                    std::to_string(b.owner);
        b.readers.insert(who);
    }
};

// --------------------------------------------------------------- emulation
struct Emu {
    unsigned m = 0, k = 0, hidden = 0, experts = 0, rows = 0, bn = 64, depth = 4;
    bool first = true, shared = false;
    std::vector<float> x, mid, out, routes;
    std::vector<float> w[2], sw[2];
    uint64_t fetches = 0, stagings = 0, barriers = 0, wrong_panel = 0, wrong_act = 0;
    std::vector<float> next_w, lds_w, next_a, lds_a;
    unsigned next_w_z = 0xffffffffu, lds_w_z = 0xffffffffu;
    unsigned next_a_tile = 0xffffffffu, next_a_z = 0xffffffffu;
    unsigned lds_a_tile = 0xffffffffu, lds_a_z = 0xffffffffu;
    Lds tag_w{"weights", -1, {}}, tag_a{"activations", -1, {}}, tag_peaks{"peaks", -1, {}};
    Probe probe;
    bool mutant_fetch_first = false;
};

float finish_hidden(float gate, float up, float route) {
    if (!std::isfinite(hm::expand(hm::bf16(gate))) || !std::isfinite(hm::expand(hm::bf16(up))))
        return std::nanf("");
    return hm::expand(hm::bf16(hm::projected_swiglu(gate, up) * route));
}

// LDS is per workgroup, so a new CTA starts from a clean slate.
void reset_probe(Emu &e) {
    e.tag_w.owner = e.tag_a.owner = e.tag_peaks.owner = -1;
    e.tag_w.readers.clear();
    e.tag_a.readers.clear();
    e.tag_peaks.readers.clear();
}

void barrier(Emu &e) {
    ++e.barriers;
    e.tag_w.readers.clear();
    e.tag_a.readers.clear();
    e.tag_peaks.readers.clear();
}

void fetch_panel(Emu &e, unsigned z, unsigned start, unsigned n, unsigned blocks) {
    const unsigned width = e.bn;
    for (unsigned q = 0; q < (e.first ? 2u : 1u); ++q)
        for (unsigned c = 0; c < width; ++c)
            for (unsigned b = 0; b < e.depth; ++b) {
                const unsigned blk = z + b;
                for (unsigned j = 0; j < 32; ++j) {
                    float v = 0.f;
                    if (start + c < n && blk < blocks) v = e.w[q][size_t(start + c) * e.k + blk * 32 + j];
                    e.next_w[((q * width + c) * e.depth + b) * 32 + j] = v;
                }
            }
    e.next_w_z = z;
    ++e.fetches;
}

void stage_weights(Emu &e, unsigned z) {
    e.lds_w = e.next_w;
    e.lds_w_z = e.next_w_z;
    if (e.lds_w_z != z) ++e.wrong_panel;
    e.probe.write(e.tag_w, long(z));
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
    e.probe.write(e.tag_a, long(tile.begin) * 1000003L + long(z));
}

void compute(Emu &e, const ExpertTile &tile, unsigned z, unsigned start, unsigned n,
             unsigned blocks, float *acc) {
    const unsigned width = e.bn;
    e.probe.read(e.tag_w, long(z));
    e.probe.read(e.tag_a, long(tile.begin) * 1000003L + long(z));
    if (!acc) return;
    for (unsigned r = 0; r < tile.rows; ++r)
        for (unsigned c = 0; c < width; ++c) {
            const unsigned col = start + c;
            if (col >= n) continue;
            for (unsigned q = 0; q < (e.first ? 2u : 1u); ++q) {
                float total = acc[size_t(q) * width + c];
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
                    const float scaled = part * 1.0f;
                    total = std::fmaf(scaled, e.sw[q][size_t(col) * blocks + blk], total);
                }
                acc[size_t(q) * width + c] = total;
            }
        }
}

void epilogue(Emu &e, const Csr &c, const ExpertTile &tile, unsigned start, unsigned n,
              const float *acc) {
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

// ------------------------------------------------------------- three nests
// original: one CTA per tile, one panel fetch per (tile, K step).
void cta_original(Emu &e, const Csr &c, const ExpertTile &tile, unsigned start) {
    const unsigned n = e.first ? e.hidden : e.k;
    const unsigned blocks = (e.first ? e.k : e.hidden) / 32;
    reset_probe(e);
    std::vector<float> acc(size_t(e.first ? 2u : 1u) * e.bn, 0.f);
    fetch_panel(e, 0, start, n, blocks);
    for (unsigned z = 0; z < blocks; z += e.depth) {
        load_activations(e, c, tile, z, 0);
        if (z) barrier(e);
        stage_weights(e, z);
        stage_activations(e, tile, z);
        barrier(e);
        if (z + e.depth < blocks) fetch_panel(e, z + e.depth, start, n, blocks);
        compute(e, tile, z, start, n, blocks, acc.data());
    }
    epilogue(e, c, tile, start, n, acc.data());
}

// q02: runtime chain loop, exactly the candidate's control flow.
void cta_q02(Emu &e, const Csr &c, const ExpertTile *tiles, unsigned length, unsigned start) {
    const unsigned n = e.first ? e.hidden : e.k;
    const unsigned blocks = (e.first ? e.k : e.hidden) / 32;
    reset_probe(e);
    std::vector<std::vector<float>> acc(length,
                                        std::vector<float>(size_t(e.first ? 2u : 1u) * e.bn, 0.f));
    fetch_panel(e, 0, start, n, blocks);
    for (unsigned z = 0; z < blocks; z += e.depth)
        for (unsigned t = 0; t < length; ++t) {
            load_activations(e, c, tiles[t], z, 0);
            if (z || t) barrier(e);
            stage_weights(e, z);
            stage_activations(e, tiles[t], z);
            barrier(e);
            const bool last = e.mutant_fetch_first ? (t == 0) : (t + 1 == length);
            if (last && z + e.depth < blocks) fetch_panel(e, z + e.depth, start, n, blocks);
            compute(e, tiles[t], z, start, n, blocks, acc[t].data());
        }
    for (unsigned t = 0; t < length; ++t) {
        if (t) barrier(e);
        epilogue(e, c, tiles[t], start, n, acc[t].data());
    }
}

// q03: the same nest with the chain index supplied by a template parameter,
// mirroring chain_visit in the delta. No runtime subscript reaches acc.
template <unsigned At, unsigned Chain, class Body>
void chain_visit(unsigned length, Body &body) {
    if constexpr (At < Chain) {
        if (At < length) body.template operator()<At>();
        chain_visit<At + 1, Chain, Body>(length, body);
    }
}

template <unsigned Chain>
void cta_q03(Emu &e, const Csr &c, const ExpertTile *tiles, unsigned length, unsigned start) {
    const unsigned n = e.first ? e.hidden : e.k;
    const unsigned blocks = (e.first ? e.k : e.hidden) / 32;
    reset_probe(e);
    std::vector<float> acc[Chain];
    auto clear = [&]<unsigned C>() { acc[C].assign(size_t(e.first ? 2u : 1u) * e.bn, 0.f); };
    chain_visit<0, Chain>(Chain, clear);
    unsigned z_now = 0;
    auto body = [&]<unsigned C>() {
        load_activations(e, c, tiles[C], z_now, 0);
        if (z_now || C) barrier(e);
        stage_weights(e, z_now);
        stage_activations(e, tiles[C], z_now);
        barrier(e);
        const bool last = e.mutant_fetch_first ? (C == 0) : (C + 1 == length);
        if (last && z_now + e.depth < blocks) fetch_panel(e, z_now + e.depth, start, n, blocks);
        compute(e, tiles[C], z_now, start, n, blocks, acc[C].data());
    };
    fetch_panel(e, 0, start, n, blocks);
    for (z_now = 0; z_now < blocks; z_now += e.depth) chain_visit<0, Chain>(length, body);
    auto tail = [&]<unsigned C>() {
        if (C) barrier(e);
        epilogue(e, c, tiles[C], start, n, acc[C].data());
    };
    chain_visit<0, Chain>(length, tail);
}

void init_emu(Emu &e, unsigned m, unsigned k, unsigned hidden, unsigned experts, unsigned rows,
              bool first) {
    e.m = m; e.k = k; e.hidden = hidden; e.experts = experts; e.rows = rows;
    e.first = first; e.shared = false; e.bn = 64; e.depth = 4;
    const size_t in_rows = first ? size_t(m) : size_t(m) * kTopK;
    const size_t in_width = first ? k : hidden;
    e.x.assign(in_rows * in_width, 0.f);
    e.mid.assign(size_t(m) * kTopK * hidden, -7.f);
    e.out.assign(size_t(m) * kTopK * k, -7.f);
    e.routes.assign(size_t(m) * kTopK, 0.5f);
    Rng rng(4242);
    for (auto &v : e.x) v = float(rng.unit() * 2.0 - 1.0);
    for (unsigned q = 0; q < 2; ++q) {
        e.w[q].assign(size_t(hidden) * k, 0.f);
        e.sw[q].assign(size_t(hidden) * (k / 32), 1.f);
        for (auto &v : e.w[q]) v = float(rng.unit() * 2.0 - 1.0);
        for (auto &v : e.sw[q]) v = 0.5f + float(rng.unit());
    }
    e.next_w.assign(size_t(2) * e.bn * e.depth * 32, 0.f);
    e.lds_w.assign(e.next_w.size(), 0.f);
    e.next_a.assign(size_t(e.depth) * 32, 0.f);
    e.lds_a.assign(e.next_a.size(), 0.f);
}

bool run_differential(unsigned m, unsigned experts, unsigned chain, unsigned k, unsigned hidden,
                      const std::vector<Route> &routes, unsigned max_experts, bool first,
                      const char *label) {
    const Csr c = build_csr(routes, m, experts, chain);
    Emu a, b, d;
    for (Emu *e : {&a, &b, &d}) init_emu(*e, m, k, hidden, experts, c.rows, first);
    for (const auto &t : c.tiles)
        if (t.id < max_experts) cta_original(a, c, t, 0);
    for (unsigned i = 0; i < c.tiles.size(); ++i) {
        if (c.tiles[i].head != i || c.tiles[i].id >= max_experts) continue;
        const unsigned len = hm::chain_length(c.tiles.data(), unsigned(c.tiles.size()), i, chain);
        cta_q02(b, c, c.tiles.data() + i, len, 0);
        if (chain == 1) cta_q03<1>(d, c, c.tiles.data() + i, len, 0);
        else if (chain == 2) cta_q03<2>(d, c, c.tiles.data() + i, len, 0);
        else if (chain == 3) cta_q03<3>(d, c, c.tiles.data() + i, len, 0);
        else cta_q03<4>(d, c, c.tiles.data() + i, len, 0);
    }
    const size_t midn = a.mid.size() * sizeof(float), outn = a.out.size() * sizeof(float);
    const bool ab = first ? std::memcmp(a.mid.data(), b.mid.data(), midn) == 0
                          : std::memcmp(a.out.data(), b.out.data(), outn) == 0;
    const bool bd = first ? std::memcmp(b.mid.data(), d.mid.data(), midn) == 0
                          : std::memcmp(b.out.data(), d.out.data(), outn) == 0;
    std::printf("  %-26s %-4s m=%-5u chain=%u tiles=%-5zu fetch %" PRIu64 "/%" PRIu64 "/%" PRIu64
                "  barrier %" PRIu64 "/%" PRIu64 "/%" PRIu64 "  stage %" PRIu64 "/%" PRIu64
                "  orig==q02 %s q02==q03 %s\n",
                label, first ? "w13" : "w2", m, chain, c.tiles.size(), a.fetches, b.fetches,
                d.fetches, a.barriers, b.barriers, d.barriers, b.stagings, d.stagings,
                ab ? "yes" : "NO", bd ? "yes" : "NO");
    expect(ab, "q02 chained nest changed the projection output");
    expect(bd, "q03 static nest differs from the q02 chained nest");
    expect(b.fetches == d.fetches, "q03 changed the panel fetch count");
    expect(b.barriers == d.barriers, "q03 changed the barrier count");
    expect(b.stagings == d.stagings, "q03 changed the LDS staging count");
    expect(b.wrong_panel == 0, "a chained tile staged a panel from another K step");
    expect(b.wrong_act == 0, "a chained tile staged activations from another tile");
    expect(d.wrong_panel == 0, "q03 staged a panel from another K step");
    expect(d.wrong_act == 0, "q03 staged activations from another tile");
    expect(d.probe.alias == 0 && d.probe.lifetime == 0, "q03 alias or lifetime violation");
    expect(b.probe.alias == 0 && b.probe.lifetime == 0, "q02 alias or lifetime violation");
    return ab && bd;
}

// ---------------------------------------------------- alias / lifetime probe
struct Policy {
    const char *name;
    bool body_barrier, epilogue_barrier;
};

void replay(Emu &e, const Csr &c, const ExpertTile *tiles, unsigned length, unsigned steps,
            Policy p) {
    const unsigned blocks = (e.first ? e.k : e.hidden) / 32;
    reset_probe(e);
    for (unsigned z = 0; z < steps * e.depth; z += e.depth)
        for (unsigned t = 0; t < length; ++t) {
            load_activations(e, c, tiles[t], z, 0);
            if ((z || t) && p.body_barrier) barrier(e);
            stage_weights(e, z);
            stage_activations(e, tiles[t], z);
            barrier(e);
            compute(e, tiles[t], z, 0, e.first ? e.hidden : e.k, blocks, nullptr);
        }
    for (unsigned t = 0; t < length; ++t) {
        if (t && p.epilogue_barrier) barrier(e);
        e.probe.write(e.tag_peaks, long(tiles[t].begin));
        barrier(e);
        e.probe.read(e.tag_peaks, long(tiles[t].begin));
    }
}

void alias_probe(unsigned m, unsigned experts, unsigned chain, const std::vector<Route> &routes,
                 const char *label) {
    const Csr c = build_csr(routes, m, experts, chain);
    unsigned heads = 0, paired = 0;
    for (unsigned i = 0; i < c.tiles.size(); ++i) {
        if (c.tiles[i].head != i) continue;
        ++heads;
        if (hm::chain_length(c.tiles.data(), unsigned(c.tiles.size()), i, chain) > 1) ++paired;
    }
    std::printf("  %-24s m=%-5u rows=%-3u heads=%-5u paired=%-5u\n", label, m, c.rows, heads, paired);
    const Policy policies[] = {
        {"q03 barriers", true, true},
        {"body barrier dropped", false, true},
        {"epilogue barrier dropped", true, false},
    };
    for (const Policy &p : policies) {
        Emu e;
        init_emu(e, m, 256, 128, experts, c.rows, true);
        e.bn = 1;
        for (unsigned i = 0; i < c.tiles.size(); ++i) {
            if (c.tiles[i].head != i) continue;
            const unsigned len = hm::chain_length(c.tiles.data(), unsigned(c.tiles.size()), i, chain);
            replay(e, c, c.tiles.data() + i, len, 2, p);
        }
        std::printf("      %-26s alias=%-6" PRIu64 " lifetime=%-6" PRIu64 " %s\n", p.name,
                    e.probe.alias, e.probe.lifetime, e.probe.first.c_str());
        // Dropping the K-loop barrier is reachable at any chain length; dropping
        // the epilogue barrier needs a chain that actually pairs two tiles.
        const bool reaches = !p.body_barrier ? true : paired > 0;
        if (p.body_barrier && p.epilogue_barrier)
            expect(e.probe.alias == 0 && e.probe.lifetime == 0,
                   "q03 barrier placement leaves an alias or lifetime hazard");
        else if (reaches)
            expect(e.probe.alias + e.probe.lifetime > 0,
                   "probe did not detect a deliberately removed barrier");
        else
            std::printf("      (no paired chain head, mutant not reachable)\n");
    }
}

// ---------------------------------------------------------- source controls
std::string slurp(const std::string &path) {
    std::ifstream f(path);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

std::string grouped_tile_text(const std::string &src) {
    const std::string anchor = "__device__ __forceinline__ void grouped_tile(";
    const size_t at = src.find(anchor);
    if (at == std::string::npos) return {};
    size_t pos = src.find('\n', at);
    while (pos != std::string::npos) {
        const size_t next = src.find('\n', pos + 1);
        if (next == std::string::npos) break;
        if (src.compare(pos + 1, 1, "}") == 0 && src.compare(next, 1, "\n") == 0)
            return src.substr(at, next - at);
        pos = next;
    }
    return {};
}

bool all_digits(const std::string &s) {
    if (s.empty()) return false;
    for (char ch : s) if (ch < '0' || ch > '9') return false;
    return true;
}

// Classify every subscript of result[] and chain[] inside grouped_tile.
//   literal  - a decimal constant
//   constant - a template parameter of grouped_tile or a constexpr local
//   unrolled - the induction variable of a full-unroll loop whose bound is a
//              compile-time constant in the same function
//   runtime  - anything else; this is what forces private scratch
struct IndexAudit {
    std::map<std::string, unsigned> kinds;
    std::vector<std::string> runtime;
};

IndexAudit audit_indices(const std::string &fn) {
    IndexAudit out;
    std::set<std::string> constants;
    for (const char *name : {"First", "Shared", "Rows", "Layout", "Chain", "C", "Q"})
        constants.insert(name);
    const std::string needle = "constexpr unsigned ";
    for (size_t p = fn.find(needle); p != std::string::npos; p = fn.find(needle, p + 1)) {
        size_t q = p + needle.size();
        std::string name;
        while (q < fn.size() && (std::isalnum(static_cast<unsigned char>(fn[q])) || fn[q] == '_'))
            name.push_back(fn[q++]);
        if (!name.empty()) constants.insert(name);
    }
    // An identifier is a static index only if every loop declaring it in this
    // function is a full-unroll loop with a compile-time bound. q02 declares c
    // twice: once in the unrolled fill loop, once in the runtime chain loop.
    std::map<std::string, bool> unrolled;
    const std::string pragma = "#pragma unroll";
    const std::string forhead = "for (unsigned ";
    const auto space = [](char ch) { return ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r'; };
    for (size_t f = fn.find(forhead); f != std::string::npos; f = fn.find(forhead, f + 1)) {
        size_t back = f;
        while (back > 0 && space(fn[back - 1])) --back;
        const bool full = back >= pragma.size() &&
                          fn.compare(back - pragma.size(), pragma.size(), pragma) == 0;
        size_t q = f + forhead.size();
        std::string var;
        while (q < fn.size() && (std::isalnum(static_cast<unsigned char>(fn[q])) || fn[q] == '_'))
            var.push_back(fn[q++]);
        const size_t lt = fn.find('<', q);
        if (var.empty() || lt == std::string::npos) continue;
        const size_t semi = fn.find(';', lt);
        if (semi == std::string::npos) continue;
        std::string bound = fn.substr(lt + 1, semi - lt - 1);
        while (!bound.empty() && space(bound.back())) bound.pop_back();
        while (!bound.empty() && space(bound.front())) bound.erase(bound.begin());
        const bool is_static = full && (all_digits(bound) || constants.count(bound) > 0);
        const auto it = unrolled.find(var);
        unrolled[var] = it == unrolled.end() ? is_static : (it->second && is_static);
    }
    for (const char *arr : {"result", "chain"}) {
        const std::string key = std::string(arr) + "[";
        for (size_t p = fn.find(key); p != std::string::npos; p = fn.find(key, p + 1)) {
            size_t q = p + key.size() - 1;
            unsigned level = 0;
            while (q < fn.size() && fn[q] == '[') {
                ++q;
                ++level;
                int depth = 1;
                std::string sub;
                while (q < fn.size() && depth) {
                    if (fn[q] == '[') ++depth;
                    else if (fn[q] == ']') { if (--depth == 0) break; }
                    sub.push_back(fn[q++]);
                }
                const char *kind = "runtime";
                if (all_digits(sub)) kind = "literal";
                else if (constants.count(sub)) kind = "constant";
                else if (unrolled.count(sub) && unrolled.at(sub)) kind = "unrolled";
                ++out.kinds[kind];
                if (!std::strcmp(kind, "runtime"))
                    out.runtime.push_back(std::string(arr) + "[" + sub + "] @" + std::to_string(level));
                ++q;
            }
        }
    }
    return out;
}

size_t count_of(const std::string &hay, const std::string &needle) {
    size_t n = 0;
    for (size_t p = hay.find(needle); p != std::string::npos; p = hay.find(needle, p + 1)) ++n;
    return n;
}

void source_controls(const std::string &patched_path, const std::string &orig_path) {
    std::printf("\n== source controls on hip/linear.hip ==\n");
    const std::string patched = slurp(patched_path), orig = slurp(orig_path);
    expect(!patched.empty() && !orig.empty(), "could not read a linear.hip under test");
    if (patched.empty() || orig.empty()) return;
    const std::string pf = grouped_tile_text(patched), of = grouped_tile_text(orig);
    expect(!pf.empty() && !of.empty(), "could not isolate grouped_tile");
    if (pf.empty() || of.empty()) return;

    const IndexAudit pa = audit_indices(pf), oa = audit_indices(of);
    auto show = [](const char *tag, const IndexAudit &a) {
        std::printf("  %-4s literal=%-3u constant=%-3u unrolled=%-3u runtime=%-3u", tag,
                    a.kinds.count("literal") ? a.kinds.at("literal") : 0u,
                    a.kinds.count("constant") ? a.kinds.at("constant") : 0u,
                    a.kinds.count("unrolled") ? a.kinds.at("unrolled") : 0u,
                    a.kinds.count("runtime") ? a.kinds.at("runtime") : 0u);
        if (!a.runtime.empty()) std::printf("  first=%s", a.runtime.front().c_str());
        std::printf("\n");
    };
    show("q02", oa);
    show("q03", pa);
    expect(!oa.runtime.empty(), "negative control: q02 candidate should still index at runtime");
    expect(pa.runtime.empty(), "patched grouped_tile still addresses result/chain at runtime");

    // Behaviour-preserving token multiset inside grouped_tile.
    const char *tokens[] = {
        "sync_lds()", "reject(err)", "store(", "finish_hidden(", "round_e4m3(",
        "activation_scale(", "mx_group_scale(", "maximum<16>", "__shared__",
        "__builtin_amdgcn_sched_barrier", "isfinite(", "load<Eight>", "load<float4>",
        "fetch_plane(", "fetch_panel(", "stage_plane(", "stage_activations(", "load_activations(",
        "grouped_dot<", "grouped_columns2<", "fabsf(", "fmaxf(", "p.jobs[", "p.routes[",
        "chain_length(", "expert<Shared>(", "return;", "continue;",
    };
    for (const char *t : tokens) {
        const size_t a = count_of(of, t), b = count_of(pf, t);
        if (a != b) std::printf("  token %-32s q02=%-3zu q03=%-3zu\n", t, a, b);
        expect(a == b, "a behaviour token changed count inside grouped_tile");
    }

    // Required structure of the delta.
    for (const char *need : {
             "Acc result[Chain][projections][columns]{}",
             "ExpertTile chain[Chain];",
             "chain_visit<0, Chain>(length, stage_chain)",
             "chain_visit<0, Chain>(length, tile_body)",
             "chain_visit<0, Chain>(length, narrow_epilogue)",
             "chain_visit<0, Chain>(length, epilogue)",
             "auto tile_body = [&]<unsigned C>(unsigned z)",
             "auto narrow_epilogue = [&]<unsigned C>()",
             "auto epilogue = [&]<unsigned C>()",
             "load_activations(chain[C], z, next_x, next_scale)",
         })
        expect(count_of(pf, need) == 1, need);
    expect(count_of(pf, "if (C + 1 == length && z + depth < blocks)") == 2,
           "the shared-fetch guard must appear once per weight-phase branch");
    expect(count_of(pf, "c + 1 == length") == 0 && count_of(pf, "result[c]") == 0 &&
               count_of(pf, "chain[c]") == 0,
           "a runtime chain subscript survived in grouped_tile");
    expect(count_of(pf, "for (unsigned c = 0; c < length; ++c)") == 0,
           "a runtime chain loop survived in grouped_tile");

    // One shared fetch per K step and no hidden fallback, whole file.
    for (const char *need : {
             "constexpr unsigned grouped_chain = 2;",
             "grouped_schedule<grouped_chain>",
             "constexpr unsigned chain = Layout == Panel::padded ? grouped_chain : 1;",
             "s.tiles[blockIdx.y].head == blockIdx.y",
             "grouped_tile<First, true, Rows, Layout, Chain>(p, err, blockIdx.y * Chain,",
         })
        expect(count_of(patched, need) == 1, need);
    expect(count_of(patched, "grouped_chain = 1") == 0, "pairing was silently reduced");

    // Nothing outside {new helper, grouped_tile} may move.
    const std::string head = "template <bool First, bool Shared, unsigned Rows, Panel Layout>\n"
                             "constexpr unsigned grouped_bn";
    const std::string tail = "template <bool First, bool Shared, unsigned Rows, Panel Layout, "
                             "unsigned Chain = 1>\n__global__ __launch_bounds__";
    const size_t ph = patched.find(head), oh = orig.find(head);
    const size_t pt = patched.find(tail), ot = orig.find(tail);
    expect(ph != std::string::npos && oh != std::string::npos, "head anchor missing");
    expect(pt != std::string::npos && ot != std::string::npos, "tail anchor missing");
    if (ph != std::string::npos && oh != std::string::npos && pt != std::string::npos &&
        ot != std::string::npos) {
        expect(patched.compare(0, ph, orig, 0, oh) == 0, "text before the delta changed");
        expect(patched.compare(pt, std::string::npos, orig, ot, std::string::npos) == 0,
               "text after the delta changed");
    }
    // The include list must not grow.
    auto includes = [](const std::string &s) {
        std::set<std::string> out;
        std::istringstream in(s);
        std::string line;
        while (std::getline(in, line))
            if (line.rfind("#include", 0) == 0) out.insert(line);
        return out;
    };
    expect(includes(patched) == includes(orig), "the include list changed");
    std::printf("  controls done, failures=%d\n", failures);
}

} // namespace

int main(int argc, char **argv) {
    const std::string patched = argc > 1 ? argv[1] : "candidate/hip/linear.hip";
    const std::string orig = argc > 2 ? argv[2] : "orig/hip/linear.hip";
    const bool quick = argc > 3 && std::string(argv[3]) == "quick";
    std::printf("Q03 static chain index checks (CPU, source-bound)\n");

    std::printf("\n== chain structure over the shapes the dispatcher can produce ==\n");
    for (unsigned m : {65u, 66u, 72u, 128u, 1024u, 1025u, 2047u, 2048u, 2049u, 4095u, 4096u}) {
        for (const char *mode : {"uniform", "zipf", "skew"}) {
            const auto routes = gen_routes(m, mode, 7 + m);
            for (unsigned chain : {1u, 2u, 3u, 4u}) {
                const Csr c = build_csr(routes, m, kExperts, chain);
                const unsigned count = unsigned(c.tiles.size());
                for (unsigned i = 0; i < count; ++i) {
                    if (c.tiles[i].head != i) continue;
                    const unsigned len = hm::chain_length(c.tiles.data(), count, i, chain);
                    if (len > chain) { std::printf("  FAIL chain longer than its bound\n"); ++failures; }
                }
            }
        }
    }
    std::printf("  structure checks done, failures=%d\n", failures);

    std::printf("\n== differential: original vs q02 chained vs q03 static (bitwise) ==\n");
    for (unsigned m : {65u, 128u, 1025u, 2049u}) {
        const auto routes = gen_routes(m, "uniform", 11 + m);
        run_differential(m, kExperts, 2, 256, 128, routes, kExperts, true, "uniform");
        run_differential(m, kExperts, 2, 256, 128, routes, kExperts, false, "uniform");
        const auto shaped = shaped_routes(m, kExperts, hm::expert_rows(m, kExperts));
        run_differential(m, kExperts, 2, 256, 128, shaped, 48, true, "shaped tails");
        run_differential(m, kExperts, 2, 256, 128, shaped, 48, false, "shaped tails");
        for (unsigned chain : {1u, 3u, 4u})
            run_differential(m, kExperts, chain, 256, 128, shaped, 48, true, "shaped tails");
    }
    if (!quick) {
        const auto routes = gen_routes(4096, "uniform", 4096);
        run_differential(4096, kExperts, 2, 256, 128, routes, 48, true, "4096-row chunk (48 exp)");
        run_differential(4096, kExperts, 2, 256, 128, routes, 48, false, "4096-row chunk (48 exp)");
        const auto zipf = gen_routes(4096, "zipf", 4096);
        run_differential(4096, kExperts, 2, 256, 128, zipf, 48, true, "4096-row zipf (48 exp)");
        run_differential(4096, kExperts, 2, 256, 128, zipf, 48, false, "4096-row zipf (48 exp)");
    }

    std::printf("\n== negative control: fetch on the first tile of a chain ==\n");
    {
        const auto routes = gen_routes(1025, "uniform", 11 + 1025);
        const Csr c = build_csr(routes, 1025, kExperts, 2);
        Emu a, b;
        for (Emu *e : {&a, &b}) init_emu(*e, 1025, 256, 128, kExperts, c.rows, true);
        for (unsigned i = 0; i < c.tiles.size(); ++i) {
            if (c.tiles[i].head != i) continue;
            const unsigned len = hm::chain_length(c.tiles.data(), unsigned(c.tiles.size()), i, 2);
            cta_q02(a, c, c.tiles.data() + i, len, 0);
        }
        b.mutant_fetch_first = true;
        for (unsigned i = 0; i < c.tiles.size(); ++i) {
            if (c.tiles[i].head != i) continue;
            const unsigned len = hm::chain_length(c.tiles.data(), unsigned(c.tiles.size()), i, 2);
            cta_q02(b, c, c.tiles.data() + i, len, 0);
        }
        const bool same = std::memcmp(a.mid.data(), b.mid.data(), a.mid.size() * sizeof(float)) == 0;
        std::printf("  fetch-first mutant: wrong_panel=%" PRIu64 " wrong_act=%" PRIu64
                    " identical=%s\n", b.wrong_panel, b.wrong_act, same ? "yes" : "no");
        expect(!same, "the differential did not catch a misplaced panel fetch");
        expect(b.wrong_panel + b.wrong_act > 0, "the staging check did not catch the mutant");
    }

    std::printf("\n== LDS alias / lifetime probe over the chain epilogue and K loop ==\n");
    for (unsigned m : {65u, 1025u, 4096u}) {
        const auto routes = gen_routes(m, "uniform", 21 + m);
        alias_probe(m, kExperts, 2, routes, "uniform chain=2");
        const auto shaped = shaped_routes(m, kExperts, hm::expert_rows(m, kExperts));
        alias_probe(m, kExperts, 2, shaped, "shaped tails chain=2");
    }

    source_controls(patched, orig);

    std::printf("\nfailures=%d\n", failures);
    return failures ? 1 : 0;
}