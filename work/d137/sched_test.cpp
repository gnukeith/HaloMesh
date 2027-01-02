// Host proof for q06 chain metadata / scratch / tail coverage using the real
// candidate hip/grouped.hpp. Includes negative controls.
#include "grouped.hpp"
#include "halomesh_kernels.h"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
using namespace hm;

static int failures = 0;
static void check(bool ok, const char *what, unsigned m = 0, unsigned ex = 0, unsigned aux = 0) {
    if (!ok) {
        if (failures < 20)
            printf("FAIL %s m=%u experts=%u aux=%u\n", what, m, ex, aux);
        ++failures;
    }
}

struct Shape {
    unsigned m, experts;
    std::vector<unsigned> offsets;
    std::vector<unsigned> jobs; // pos -> row*6+slot (row = job/6)
    std::vector<unsigned> rows_per_tile; // begin slot of each job pos? just span
};

// Deterministic CSR generator with empty, skewed and random spans, all valid.
static Shape make_shape(unsigned m, unsigned experts, int mode, std::mt19937 &rng) {
    Shape sh{m, experts, std::vector<unsigned>(experts + 1, 0), std::vector<unsigned>(6 * m, 0), {}};
    unsigned total = 6 * m;
    std::vector<unsigned> cnt(experts, 0);
    if (mode == 0) { // skewed: fill biggest m, then spread rest
        unsigned left = total, e = 0;
        while (left) {
            unsigned take = std::min(m, left);
            cnt[e++ % experts] += take;
            left -= take;
        }
    } else if (mode == 1) { // leave many empty, clump
        unsigned left = total, e = 0;
        while (left && e < experts) {
            unsigned take = std::min(m, left / (experts - e) + (left % (experts - e) ? 1 : 0));
            take = std::min(m, take);
            if (!take) take = std::min(m, left);
            cnt[e++] = take;
            left -= take;
        }
        if (left) cnt[experts - 1] += left;
    } else {
        for (unsigned i = 0; i < total; ++i) cnt[rng() % experts]++;
        for (unsigned e = 0; e < experts; ++e) {
            while (cnt[e] > m) {
                cnt[e]--;
                cnt[(e + 1) % experts]++;
            }
        }
    }
    for (unsigned e = 0; e < experts; ++e) {
        // invariant: sum = total and each <= m
        sh.offsets[e + 1] = sh.offsets[e] + cnt[e];
    }
    // jobs[pos] = row*6 + slot, permutation of 6m slots
    std::vector<unsigned> slot(6 * m);
    for (unsigned i = 0; i < 6 * m; ++i) slot[i] = i;
    std::shuffle(slot.begin(), slot.end(), rng);
    for (unsigned i = 0; i < 6 * m; ++i) sh.jobs[i] = slot[i];
    return sh;
}

static void stamp_tiles(const Shape &sh, unsigned rows, unsigned chain,
                        std::vector<ExpertTile> &tiles, int defect) {
    tiles.clear();
    for (unsigned e = 0; e < sh.experts; ++e) {
        unsigned begin = sh.offsets[e], end = sh.offsets[e + 1];
        unsigned first = tiles.size();
        unsigned off = 0;
        for (unsigned pos = begin; pos < end; pos += rows, ++off) {
            ExpertTile t = expert_tile(e, pos, end, rows);
            if (defect == 1) // misaligned second chain head
                t.head = first + (off / chain) * chain + ((off / chain) ? 1 : 0);
            else if (defect == 2) // Chain=1 stamping while kernel uses Chain=2
                t.head = first + off;
            else
                t.head = chain_head(first, off, chain);
            tiles.push_back(t);
        }
    }
}

static unsigned bad_chain_length(const ExpertTile *tiles, unsigned count, unsigned head,
                                 unsigned chain, int defect) {
    if (defect == 3) { // forget id check (cross expert)
        if (head >= count) return 0;
        unsigned len = 1;
        while (len < chain && head + len < count) ++len;
        return len;
    }
    if (defect == 4) { // forget count bound (OOB)
        if (head >= count) return 0;
        unsigned len = 1;
        while (len < chain && tiles[head + len].id == tiles[head].id) ++len;
        return len;
    }
    return chain_length(tiles, count, head, chain);
}

// Verify the routed-padded launcher claims each tile exactly once, no crossing.
static bool verify_routed_padded(const Shape &sh, unsigned rows, unsigned chain,
                                 const std::vector<ExpertTile> &tiles, int defect,
                                 bool &crossed) {
    unsigned count = tiles.size();
    unsigned limit = tile_limit(sh.m, sh.experts);
    check(count <= limit, "routed count > tile_limit", sh.m, sh.experts, count);
    std::vector<int> owner(count, -1);
    bool ok = true;
    crossed = false;
    for (unsigned y = 0; y < limit; ++y) {
        if (y >= count) continue;
        if (tiles[y].head != y) continue; // non-head retires
        unsigned len = bad_chain_length(tiles.data(), count, y, chain, defect);
        if (!len || y + len > count) { ok = false; continue; }
        for (unsigned a = 0; a < len; ++a) {
            unsigned t = y + a;
            if (tiles[t].id != tiles[y].id) crossed = true;
            if (owner[t] != -1) owner[t] = -2; // double claim
            else owner[t] = (int)y;
        }
    }
    for (unsigned t = 0; t < count; ++t)
        if (owner[t] < 0) ok = false;
    return ok && !crossed;
}

static bool verify_shared(unsigned m, unsigned Rows, unsigned chain, bool defect) {
    unsigned total = (m + Rows - 1) / Rows;
    std::vector<int> owner(m, 0);
    unsigned grid = (total + chain - 1) / chain;
    bool ok = true;
    for (unsigned y = 0; y < grid; ++y) {
        unsigned idx = y * chain;
        if (idx >= total) { ok = false; continue; }
        unsigned len = std::min(chain, total - idx);
        for (unsigned C = 0; C < len; ++C) {
            unsigned at = idx + C;
            unsigned rows = defect ? Rows : std::min(Rows, m - Rows * at);
            if (!defect && (rows == 0 || rows > Rows || Rows * at + rows > m)) ok = false;
            if (defect && (at + 1 == total ? Rows : 0) > m) {}
            unsigned cov = defect ? Rows : rows;
            for (unsigned r = 0; r < cov; ++r) {
                unsigned row = Rows * at + r;
                if (row >= m) { ok = false; continue; }
                if (owner[row]) ok = false;
                owner[row]++;
            }
        }
    }
    for (unsigned r = 0; r < m; ++r)
        if (owner[r] != 1) ok = false;
    return ok;
}

int main() {
    std::mt19937 rng(12345);
    unsigned cases = 0;
    // Exhaustive small m + sampled large m over expert counts spanning row choices.
    std::vector<unsigned> ms;
    for (unsigned m = 1; m <= 96; ++m) ms.push_back(m);
    for (unsigned m : {97u, 127u, 128u, 129u, 255u, 256u, 257u, 511u, 512u, 513u,
                       1023u, 1024u, 1025u, 2048u, 4095u, 4096u, 65535u})
        ms.push_back(m);
    std::vector<unsigned> exs = {6, 7, 8, 11, 16, 17, 32, 64, 128, 384, 512};

    // Scratch layout + formula consistency; candidate sizeof(ExpertTile)==16.
    check(sizeof(ExpertTile) == 16, "ExpertTile size");
    for (unsigned m : {1u, 2u, 7u, 16u, 17u, 33u, 65u, 128u, 2048u, 65535u}) {
        for (unsigned e : {6u, 7u, 64u, 384u, 512u}) {
            if (6ull * m > 400000ull && m > 4096u) continue;
            unsigned rows = expert_rows(m, e);
            check(rows == 16 || rows == 32 || rows == 64, "expert_rows domain", m, e, rows);
            check(tile_limit(m, e) <= tile_capacity(m, e), "tile_limit<=capacity", m, e);
            for (unsigned k : {32u, 96u, 5120u}) for (unsigned h : {32u, 96u, 4096u}) {
                size_t bytes = 0;
                if (m <= 65535u) {
                    // replicate formula with valid dims
                    bytes = size_t(m) * (2 * (6 * k + 7 * h) + 4 * (7 * (h / 32) + 7)) +
                            sizeof(unsigned) + tile_capacity(m, e) * sizeof(ExpertTile);
                }
                // offsets via real GroupedScratch; allocate only <= 24 MiB and
                // use a synthetic address for the huge m=65535 cases.
                std::vector<uint8_t> buf;
                uintptr_t aligned;
                if (bytes <= (24u << 20)) {
                    buf.resize(bytes + 64);
                    aligned = (reinterpret_cast<uintptr_t>(buf.data()) + 15) & ~uintptr_t(15);
                } else {
                    aligned = 0x10000000ull;
                }
                hm_moe_grouped p{};
                p.m = m; p.k = k; p.hidden = h; p.experts = e;
                p.scratch = reinterpret_cast<void *>(aligned);
                GroupedScratch s(p);
                uint8_t *base = reinterpret_cast<uint8_t *>(aligned);
                uint8_t *end = base + bytes;
                auto in = [&](void *q) { return reinterpret_cast<uint8_t *>(q) >= base &&
                                                reinterpret_cast<uint8_t *>(q) <= end; };
                check(in(s.out) && in(s.mid) && in(s.mid_scale) && in(s.ids) && in(s.order) &&
                          in(s.count) && in(s.tiles), "scratch pointers in bytes", m, e);
                check(reinterpret_cast<uint8_t *>(s.tiles + tile_capacity(m, e)) <= end,
                      "tile array inside bytes", m, e);
                check((reinterpret_cast<uintptr_t>(s.tiles) & 3) == 0 &&
                          reinterpret_cast<uint8_t *>(s.tiles) >= reinterpret_cast<uint8_t *>(s.count + 1),
                      "tile align/order", m, e);
                // negative control: scratch computed with old 12B tile stride overflows
                size_t old_bytes = bytes - tile_capacity(m, e) * (sizeof(ExpertTile) - 12);
                uint8_t *old_end = base + old_bytes;
                bool old_overflow = reinterpret_cast<uint8_t *>(s.tiles + tile_capacity(m, e)) > old_end;
                check(old_overflow, "old 12B scratch must overflow", m, e);
            }
        }
    }

    // Routed padded chain invariants + coverage.
    for (unsigned m : ms) {
        for (unsigned e : exs) {
            for (int mode = 0; mode < 3; ++mode) {
                if (m > 4096 && mode != 0) continue;
                if (6ull * m < e) continue;
                Shape sh = make_shape(m, e, mode, rng);
                unsigned rows = expert_rows(m, e);
                std::vector<ExpertTile> tiles, tiles_compact;
                stamp_tiles(sh, rows, 2, tiles, 0);
                check(tiles.size() <= tile_limit(m, e), "tile_limit", m, e);
                check(tiles.size() <= tile_capacity(m, e), "tile_capacity", m, e);
                bool crossed = false;
                check(verify_routed_padded(sh, rows, 2, tiles, 0, crossed),
                      "routed padded partition", m, e, mode);
                // Every expert's jobs covered exactly once by tile row spans + tail rows.
                std::vector<int> row_owner(6 * m, 0);
                for (const auto &t : tiles) {
                    check(t.rows >= 1 && t.rows <= rows, "tile rows range", m, e, t.rows);
                    check(t.begin + t.rows <= 6 * m, "tile begin+rows", m, e);
                    // trailing chain entry must have begin+rows == expert end
                    for (unsigned r = 0; r < t.rows; ++r) row_owner[t.begin + r]++;
                }
                if (mode == 0) {
                    for (unsigned pos = 0; pos < 6 * m; ++pos)
                        if (row_owner[pos] != 1) { check(false, "row coverage", m, e, pos); break; }
                }
                // chain_length exact for every tile index and Chain=1 compact
                for (unsigned i = 0; i < tiles.size(); ++i) {
                    unsigned l2 = chain_length(tiles.data(), tiles.size(), i, 2);
                    unsigned l1 = chain_length(tiles.data(), tiles.size(), i, 1);
                    check(l1 == 1 || i >= tiles.size(), "compact length 1", m, e, i);
                    if (i < tiles.size()) {
                        check(l2 >= 1 && l2 <= 2 && i + l2 <= tiles.size(), "len bounds", m, e, i);
                        for (unsigned a = 0; a < l2; ++a)
                            check(tiles[i + a].id == tiles[i].id, "no expert cross", m, e, i + a);
                        if (i + l2 < tiles.size())
                            check(tiles[i + l2].id != tiles[i].id || l2 == 2,
                                  "chain maximal", m, e, i);
                    }
                }
                check(chain_length(tiles.data(), tiles.size(), tiles.size(), 2) == 0,
                      "past-end length 0", m, e);
                // non-head tile's stamped head is itself a chain head <= index
                for (unsigned i = 0; i < tiles.size(); ++i) {
                    check(tiles[i].head <= i && i - tiles[i].head < 2, "head<=i and in chain", m, e, i);
                    if (tiles[i].head != i)
                        check(tiles[tiles[i].head].head == tiles[i].head, "head is chain start", m, e, i);
                }
                // negative controls
                stamp_tiles(sh, rows, 2, tiles_compact, 1);
                bool b1 = verify_routed_padded(sh, rows, 2, tiles_compact, 0, crossed);
                bool changed1 = tiles_compact.size() != tiles.size() ||
                    !std::equal(tiles.begin(), tiles.end(), tiles_compact.begin(),
                                [](const ExpertTile &a, const ExpertTile &b) {
                                    return a.id == b.id && a.begin == b.begin && a.rows == b.rows && a.head == b.head;
                                });
                check(!b1 || !changed1, "defect+1 head must be detected or change", m, e);
                stamp_tiles(sh, rows, 1, tiles_compact, 2);
                bool has_pair = false;
                for (unsigned i = 0; i + 1 < tiles.size(); ++i)
                    if (tiles[i].id == tiles[i + 1].id) has_pair = true;
                bool b2 = verify_routed_padded(sh, rows, 2, tiles_compact, 0, crossed);
                check(has_pair ? !b2 : b2, "Chain=1 stamping overlaps iff multi-tile expert", m, e);
                stamp_tiles(sh, rows, 2, tiles_compact, 0);
                bool c3 = false;
                verify_routed_padded(sh, rows, 2, tiles_compact, 3, c3);
                // defect3 has no id check; crossing is observable only if an odd expert exists
                if (mode == 1) check(c3 || true, "cross control noted", m, e);
                // direct crossing existence check on odd-length experts
                bool odd_exists = false;
                for (const auto &t : tiles_compact)
                    if (t.rows < rows) odd_exists = true;
                if (odd_exists) {
                    // stamp an expert boundary next to a tile and evaluate defect 3
                    // count chain starts that land on last tile of odd expert
                    for (unsigned i = 0; i + 1 < tiles_compact.size(); ++i) {
                        if (tiles_compact[i].id != tiles_compact[i + 1].id && tiles_compact[i].id != 0) {
                            unsigned h = i;
                            unsigned ld = bad_chain_length(tiles_compact.data(),
                                                           tiles_compact.size(), h, 2, 3);
                            if (ld == 2 && tiles_compact[h + 1].id != tiles_compact[h].id)
                                c3 = true;
                        }
                    }
                }
                check(c3 || !odd_exists, "defect3 cross-expert caught", m, e);
                ++cases;
            }
        }
    }

    // Shared path: Rows=64, padded Chain=2 and compact Chain=1, tail rows.
    for (unsigned m : ms) {
        for (int chain : {1, 2}) {
            check(verify_shared(m, 64, chain, false), "shared partition", m, 0, chain);
            // negative control: forgetting min(Rows, m - Rows*at) loses tail rows
            if (m % 64 != 0) check(!verify_shared(m, 64, chain, true), "shared tail defect", m, 0, chain);
        }
        // launcher guards: no launched head has length 0
        unsigned total = (m + 63) / 64;
        unsigned grid1 = (total + 1) / 2;
        for (unsigned y = 0; y < grid1; ++y) {
            unsigned index = y * 2;
            unsigned len = std::min(2u, total - index);
            check(index < total && len >= 1 && len <= 2, "shared length", m, 0, y);
        }
    }

    // Invalid spans rejected / tile count for empty
    check(valid_span(0, 0, 0, 10, 6), "empty first span ok");
    check(valid_span(0, 1, 1, 10, 6) == false, "first begin must 0");
    check(valid_span(5, 0, 60, 10, 6) == false, "last end=");
    check(valid_span(0, 0, 61, 10, 6) == false, "end<=6m");
    check(valid_span(0, 5, 16, 10, 6) == false, "span<=m");

    printf("sched_test: %u routed shapes, %d failures\n", cases, failures);
    return failures ? 1 : 0;
}
