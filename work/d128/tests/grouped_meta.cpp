// Host validation of the real grouped.hpp chain metadata contract.
// Builds ragged CSR tile lists with expert_rows/expert_tile/chain_head and
// verifies every tile belongs to exactly one chain, no chain crosses an
// expert or overruns, for both routed and shared paths and chain=2/chain=1.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "grouped.hpp"

using namespace hm;

namespace {
struct Scenario {
    const char *name;
    unsigned m, experts;
    std::vector<unsigned> spans;
};

[[noreturn]] void fail(const char *what, const Scenario &sc, unsigned value = 0) {
    std::fprintf(stderr, "FAIL %s: %s value=%u m=%u experts=%u\n", sc.name, what, value, sc.m,
                 sc.experts);
    std::exit(1);
}

struct ChainSummary {
    unsigned tiles = 0, heads = 0, len1 = 0, len2 = 0;
    unsigned ragged_len2 = 0, min_rows = 0, max_rows = 0;
    std::vector<unsigned> lengths;
};

ChainSummary verify_chain(const std::vector<ExpertTile> &tiles, unsigned chain,
                          unsigned max_rows, const Scenario &sc) {
    unsigned count = static_cast<unsigned>(tiles.size());
    std::vector<unsigned> cover(count, 0);
    for (unsigned i = 0; i < count; ++i) {
        if (tiles[i].rows < 1 || tiles[i].rows > max_rows)
            fail("tile rows out of range", sc, tiles[i].rows);
        unsigned h = tiles[i].head;
        if (h >= count) fail("head out of range", sc, h);
        if (tiles[h].head != h) fail("head does not point at a chain head", sc, h);
        if (tiles[h].id != tiles[i].id) fail("tile chain crosses expert", sc, i);
        unsigned len = chain_length(tiles.data(), count, h, chain);
        if (len < 1 || len > chain) fail("chain_length out of bounds", sc, len);
        if (h + len > count) fail("chain overruns tile array", sc, h);
        if (i < h || i >= h + len) fail("tile outside its head chain", sc, i);
    }
    ChainSummary out;
    out.tiles = count;
    out.min_rows = count ? tiles[0].rows : 0;
    out.max_rows = count ? tiles[0].rows : 0;
    for (unsigned i = 0; i < count; ++i) {
        out.min_rows = std::min(out.min_rows, tiles[i].rows);
        out.max_rows = std::max(out.max_rows, tiles[i].rows);
    }
    for (unsigned h = 0; h < count; ++h) {
        if (tiles[h].head != h) continue;
        unsigned len = chain_length(tiles.data(), count, h, chain);
        if (len < 1 || len > chain) fail("head chain_length out of bounds", sc, h);
        if (h + len > count) fail("head chain overruns", sc, h);
        for (unsigned j = h; j < h + len; ++j) {
            if (tiles[j].id != tiles[h].id) fail("head chain crosses expert", sc, h);
            if (tiles[j].head != h) fail("head chain contains foreign head", sc, j);
            cover[j] += 1;
        }
        out.heads += 1;
        if (len == 1) out.len1 += 1;
        else if (len == 2) {
            out.len2 += 1;
            if (tiles[h + 1].rows < max_rows) out.ragged_len2 += 1;
        } else fail("unexpected chain length >2", sc, len);
        out.lengths.push_back(len);
    }
    for (unsigned i = 0; i < count; ++i)
        if (cover[i] != 1) fail("tile not covered exactly once", sc, i);
    if (count && chain_length(tiles.data(), count, count, chain) != 0)
        fail("out-of-range head did not return length 0", sc, count);
    return out;
}

void print_lengths(const std::vector<unsigned> &v) {
    std::printf("[");
    for (size_t i = 0; i < v.size(); ++i) std::printf("%s%u", i ? "," : "", v[i]);
    std::printf("]");
}

void run_case(const Scenario &sc) {
    unsigned total = 0;
    for (unsigned s : sc.spans) total += s;
    if (total != 6 * sc.m) fail("spans do not sum to 6*m", sc, total);
    if (sc.spans.size() != sc.experts) fail("spans size != experts", sc, sc.spans.size());
    std::vector<unsigned> offsets(sc.experts + 1, 0);
    for (unsigned e = 0; e < sc.experts; ++e) {
        offsets[e + 1] = offsets[e] + sc.spans[e];
        if (!valid_span(e, offsets[e], offsets[e + 1], sc.m, sc.experts))
            fail("invalid CSR span", sc, e);
    }
    if (offsets[0] != 0 || offsets[sc.experts] != 6 * sc.m)
        fail("CSR endpoints invalid", sc);
    unsigned rows = expert_rows(sc.m, sc.experts);
    unsigned expected_rows = 0;
    if (sc.name[0] == 'r') {
        // Names encode the expected rows class: r16_..., r32_..., r64_...
        if (sc.name[1] == '1' && sc.name[2] == '6') expected_rows = 16;
        if (sc.name[1] == '3' && sc.name[2] == '2') expected_rows = 32;
        if (sc.name[1] == '6' && sc.name[2] == '4') expected_rows = 64;
        if (rows != expected_rows) fail("expert_rows class mismatch", sc, rows);
    }
    unsigned limit = tile_limit(sc.m, sc.experts);
    unsigned capacity = tile_capacity(sc.m, sc.experts);

    // Routed: padded chain=2 and compact chain=1.
    for (unsigned chain : {2u, 1u}) {
        std::vector<ExpertTile> tiles;
        for (unsigned e = 0; e < sc.experts; ++e) {
            unsigned first = static_cast<unsigned>(tiles.size());
            unsigned offset = 0;
            for (unsigned pos = offsets[e]; pos < offsets[e + 1]; pos += rows, ++offset) {
                ExpertTile tile = expert_tile(e, pos, offsets[e + 1], rows);
                tile.head = chain_head(first, offset, chain);
                tiles.push_back(tile);
            }
        }
        if (tiles.size() > limit) fail("tile count exceeds tile_limit", sc, tiles.size());
        if (tiles.size() > capacity) fail("tile count exceeds tile_capacity", sc, tiles.size());
        ChainSummary sum = verify_chain(tiles, chain, rows, sc);
        std::printf("{\"kind\":\"routed\",\"name\":\"%s\",\"m\":%u,\"experts\":%u,\"rows\":%u,"
                    "\"chain\":%u,\"tiles\":%u,\"heads\":%u,\"len1\":%u,\"len2\":%u,"
                    "\"ragged_len2\":%u,\"min_tile_rows\":%u,\"max_tile_rows\":%u,"
                    "\"tile_limit\":%u,\"tile_capacity\":%u,\"lengths\":",
                    sc.name, sc.m, sc.experts, rows, chain, sum.tiles, sum.heads, sum.len1,
                    sum.len2, sum.ragged_len2, sum.min_rows, sum.max_rows, limit, capacity);
        print_lengths(sum.lengths);
        std::printf("}\n");
    }

    // Shared: padded chain=2 and compact chain=1; total = ceil(m / 64).
    for (unsigned chain : {2u, 1u}) {
        std::vector<ExpertTile> tiles;
        unsigned total_tiles = (sc.m + 63) / 64;
        for (unsigned at = 0; at < total_tiles; ++at) {
            unsigned begin = 64 * at;
            unsigned rem = sc.m > begin ? sc.m - begin : 0;
            unsigned tile_rows = rem < 64 ? rem : 64;
            ExpertTile tile{sc.experts, begin, tile_rows, chain_head(0, at, chain)};
            tiles.push_back(tile);
        }
        ChainSummary sum = verify_chain(tiles, chain, 64, sc);
        std::printf("{\"kind\":\"shared\",\"name\":\"%s\",\"m\":%u,\"rows\":64,"
                    "\"chain\":%u,\"tiles\":%u,\"heads\":%u,\"len1\":%u,\"len2\":%u,"
                    "\"ragged_len2\":%u,\"min_tile_rows\":%u,\"max_tile_rows\":%u,"
                    "\"lengths\":",
                    sc.name, sc.m, chain, sum.tiles, sum.heads, sum.len1, sum.len2,
                    sum.ragged_len2, sum.min_rows, sum.max_rows);
        print_lengths(sum.lengths);
        std::printf("}\n");
    }
}
} // namespace

int main() {
    std::vector<Scenario> cases = {
        {"r16_ragged", 34, 13, {34, 34, 34, 20, 20, 20, 6, 6, 6, 6, 6, 6, 6}},
        {"r32_ragged", 66, 13, {66, 66, 66, 50, 50, 50, 7, 7, 7, 7, 7, 7, 6}},
        {"r64_ragged", 130, 7, {130, 130, 130, 130, 130, 70, 60}},
    };
    for (const Scenario &sc : cases) run_case(sc);
    return 0;
}
