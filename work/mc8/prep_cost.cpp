// prep_cost.cpp  --  mc8
//
// Measures the HOST-side cost of the Engram gather preparation phase, i.e. the
// work that runs before the first NVMe read of a step is submitted.
//
// This is device-independent: no NVMe, no target, no model payload, no cluster
// access, no speed claim about the cluster. Dev CPU only -- these numbers are
// NOT the target's. They are an analogous-CPU measurement of a host-side cost.
//
// Source transcribed (read-only, never executed):
//   engram_io.cpp:1675-1706  request build (bounds check, set_row, tier0/tier1, chunk)
//   engram_io.cpp:1727-1732  std::sort by (row, index) over ALL requests
//   engram_io.cpp:1737-1766  block grouping over ALL requests
//   engram_io.cpp:1767-1774  std::sort by (earliest_chunk, block) over ALL blocks
//   math.cpp:170-189         engram_hash_row
//   forward.cpp:2920-2946    host-side hash for the whole step, both layers
//
// Two variants are timed:
//   source      hash all rows (both layers), build all requests, sort all,
//               group all, sort all blocks -- then submit the first read
//   incremental hash chunk 0 only, build/sort/group/sort chunk 0, submit; then
//               continue chunk by chunk, deduplicating blocks across chunks
//
// The incremental variant must produce the SAME ordered block submission list as
// the source. The program asserts that, so a mismatch is a hard failure. The
// equality holds because a block's earliest_chunk is the chunk in which it is
// first seen, chunks are processed in order, and the source sorts by
// (earliest_chunk, block) -- so per-chunk sorting concatenates to the same order.

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace {

// ---------------------------------------------------------------- constants
// halomesh_transport.h:568-585
constexpr uint32_t BLOCK_BYTES      = 4096u;
constexpr uint32_t ROWS_PER_BLOCK   = 15u;
constexpr uint32_t N_HEADS          = 8u;
constexpr uint32_t COLS             = 24u;
constexpr uint32_t LAYERS           = 2u;
constexpr uint32_t MAX_NGRAM        = 4u;
constexpr uint32_t COMPRESSED_VOCAB = 99092u;
constexpr int64_t  DEAD             = -1;
constexpr uint32_t COLS_PER_RANK    = 8u;
constexpr uint32_t WORLD            = 3u;
// engram_io.cpp:388
constexpr uint32_t OWNER_ROTATION   = 2u;
// runtime_internal.hpp:235
constexpr uint32_t CHUNK_ROWS       = 256u;
// runtime_internal.hpp:106
constexpr int64_t  PAD_TOKEN_ID     = 2;

// engram_io.cpp:358-383
constexpr uint64_t kPrimes[LAYERS][COLS] = {
    {16000057, 16000079, 16000081, 16000097, 16000121, 16000129, 16000133, 16000183,
     16000189, 16000207, 16000211, 16000253, 16000277, 16000289, 16000307, 16000321,
     16000339, 16000381, 16000393, 16000399, 16000403, 16000409, 16000447, 16000463},
    {16000477, 16000487, 16000499, 16000507, 16000511, 16000573, 16000609, 16000627,
     16000667, 16000669, 16000693, 16000697, 16000711, 16000729, 16000759, 16000769,
     16000781, 16000799, 16000813, 16000819, 16000841, 16000877, 16000879, 16000889},
};
constexpr uint64_t kOffsets[LAYERS][COLS] = {
    {0, 16000057, 32000136, 48000217, 64000314, 80000435, 96000564, 112000697,
     128000880, 144001069, 160001276, 176001487, 192001740, 208002017, 224002306,
     240002613, 256002934, 272003273, 288003654, 304004047, 320004446, 336004849,
     352005258, 368005705},
    {0, 16000477, 32000964, 48001463, 64001970, 80002481, 96003054, 112003663,
     128004290, 144004957, 160005626, 176006319, 192007016, 208007727, 224008456,
     240009215, 256009984, 272010765, 288011564, 304012377, 320013196, 336014037,
     352014914, 368015793},
};
// math.cpp:14-17 (identical to engram_io.cpp:378-381)
constexpr uint64_t kMult[LAYERS][MAX_NGRAM] = {
    {76632096046245ULL, 4839876093313ULL, 35959672319349ULL, 73987337458391ULL},
    {67716810739261ULL, 51510806800915ULL, 30921347202721ULL, 82619226485591ULL},
};

void die(const char *m) { std::fprintf(stderr, "FATAL: %s\n", m); std::exit(2); }

uint64_t mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next() { return mix64(s += 0x9e3779b97f4a7c15ULL); }
    uint32_t below(uint32_t n) { return uint32_t(next() % n); }
};

// ------------------------------------------------- Engram layout per rank
// engram_io.cpp:1086-1093
uint32_t column_owner(uint32_t col) {
    uint32_t ngram_idx = col / N_HEADS, head = col % N_HEADS;
    return (head + ngram_idx + OWNER_ROTATION) % WORLD;
}

struct RankLayout {
    uint32_t col[COLS_PER_RANK];
    uint64_t start[LAYERS][COLS_PER_RANK];
    uint64_t local_rows[LAYERS];
    uint64_t blocks[LAYERS];
    uint64_t row_limit[LAYERS];
};

RankLayout make_layout(uint32_t rank) {
    RankLayout L{};
    uint32_t n = 0;
    for (uint32_t c = 0; c < COLS; ++c) if (column_owner(c) == rank) L.col[n++] = c;
    if (n != COLS_PER_RANK) die("rank does not own 8 columns");
    for (uint32_t li = 0; li < LAYERS; ++li) {
        uint64_t cursor = 0;
        for (uint32_t j = 0; j < COLS_PER_RANK; ++j) {
            L.start[li][j] = cursor;
            cursor += kPrimes[li][L.col[j]];
        }
        L.local_rows[li] = cursor;
        L.blocks[li] = (cursor + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK;
        L.row_limit[li] = L.blocks[li] * ROWS_PER_BLOCK;
    }
    return L;
}

// ------------------------------------------------------- hash (math.cpp:170)
void hash_row(int layer, const int64_t tokens[MAX_NGRAM], uint32_t out[COLS], int64_t pad_id) {
    int64_t tok[MAX_NGRAM];
    bool blocked = false;
    for (uint32_t s = 0; s < MAX_NGRAM; ++s) {
        blocked = blocked || tokens[s] == DEAD;
        tok[s] = blocked ? pad_id : tokens[s];
    }
    uint64_t rolling = uint64_t(tok[0]) * kMult[layer][0];
    for (uint32_t i = 1; i < MAX_NGRAM; ++i) {
        rolling ^= uint64_t(tok[i]) * kMult[layer][i];
        uint32_t ngram = i - 1;
        for (uint32_t head = 0; head < N_HEADS; ++head) {
            uint32_t col = ngram * N_HEADS + head;
            out[col] = uint32_t(kOffsets[layer][col] + rolling % kPrimes[layer][col]);
        }
    }
}

// forward.cpp:2937-2939 local-row mapping
void hash_rows_range(const RankLayout &L, int li, const std::vector<int64_t> &toks,
                     uint32_t lo, uint32_t hi, std::vector<uint64_t> &ids) {
    uint32_t hr[COLS];
    for (uint32_t r = lo; r < hi; ++r) {
        int64_t t[MAX_NGRAM];
        for (uint32_t s = 0; s < MAX_NGRAM; ++s) {
            uint64_t p = uint64_t(r) + s;
            t[s] = p < toks.size() ? toks[p] : DEAD;   // forward.cpp:2928-2945 window
        }
        hash_row(li, t, hr, PAD_TOKEN_ID);
        for (uint32_t j = 0; j < COLS_PER_RANK; ++j) {
            uint32_t col = L.col[j];
            ids[size_t(r) * COLS_PER_RANK + j] =
                L.start[li][j] + (uint64_t(hr[col]) - kOffsets[li][col]);
        }
    }
}

// engram_reader.hpp:53-57
struct Req { uint64_t row; uint32_t index; uint32_t chunk; };
// engram_reader.hpp:58-65
struct BlockDesc { uint64_t block; uint32_t req_begin, req_end;
                   uint32_t chunk_begin, chunk_end; uint32_t earliest_chunk; };

using Clock = std::chrono::steady_clock;
static inline uint64_t now_ns() {
    return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                        Clock::now().time_since_epoch()).count());
}

struct Phases { uint64_t hash = 0, build = 0, sort_req = 0, group = 0, sort_blk = 0;
                uint64_t first_submittable = 0, total = 0; };

// ---------------------------------------------------------- source variant
// Everything before the first read is submitted, exactly as the source orders it.
void prep_source(const RankLayout &L, int li, const std::vector<int64_t> &toks,
                 uint32_t rows, std::vector<uint64_t> &ids,
                 std::vector<uint64_t> &order_out, Phases &ph) {
    const uint64_t t_start = now_ns();
    const uint32_t total = rows * COLS_PER_RANK;
    const uint64_t block_div = uint64_t(COLS_PER_RANK) * CHUNK_ROWS;
    const uint32_t num_chunks = (rows + CHUNK_ROWS - 1) / CHUNK_ROWS;

    uint64_t t = now_ns();
    hash_rows_range(L, li, toks, 0, rows, ids);
    ph.hash += now_ns() - t;

    t = now_ns();
    std::vector<Req> reqs;
    reqs.reserve(total);
    for (uint32_t idx = 0; idx < total; ++idx) {
        uint64_t row = ids[idx];
        if (row >= L.row_limit[li]) die("row out of range");
        uint32_t chunk = uint32_t(idx / block_div);
        if (chunk >= num_chunks) chunk = num_chunks - 1;
        reqs.push_back({row, idx, chunk});
    }
    ph.build += now_ns() - t;

    t = now_ns();
    std::sort(reqs.begin(), reqs.end(), [](const Req &a, const Req &b) {
        if (a.row != b.row) return a.row < b.row;
        return a.index < b.index;
    });
    ph.sort_req += now_ns() - t;

    t = now_ns();
    std::vector<BlockDesc> blocks;
    std::vector<uint32_t> block_chunks;
    std::vector<uint32_t> pending(num_chunks, 0), done(num_chunks, 0);
    std::vector<uint32_t> tmp;
    size_t pos = 0;
    while (pos < reqs.size()) {
        const uint64_t block = reqs[pos].row / ROWS_PER_BLOCK;
        const uint32_t req_begin = uint32_t(pos);
        tmp.clear();
        while (pos < reqs.size() && reqs[pos].row / ROWS_PER_BLOCK == block) {
            tmp.push_back(reqs[pos].chunk);
            ++pos;
        }
        std::sort(tmp.begin(), tmp.end());
        tmp.erase(std::unique(tmp.begin(), tmp.end()), tmp.end());
        const uint32_t cb = uint32_t(block_chunks.size());
        for (uint32_t c : tmp) { block_chunks.push_back(c); ++pending[c]; }
        blocks.push_back({block, req_begin, uint32_t(pos), cb,
                          uint32_t(block_chunks.size()), tmp[0]});
    }
    ph.group += now_ns() - t;

    t = now_ns();
    std::sort(blocks.begin(), blocks.end(), [](const BlockDesc &a, const BlockDesc &b) {
        if (a.earliest_chunk != b.earliest_chunk) return a.earliest_chunk < b.earliest_chunk;
        return a.block < b.block;
    });
    ph.sort_blk += now_ns() - t;

    ph.first_submittable += now_ns() - t_start;
    ph.total += now_ns() - t_start;

    order_out.clear();
    order_out.reserve(blocks.size());
    for (const BlockDesc &b : blocks) order_out.push_back(b.block);
}

// ----------------------------------------------------- incremental variant
// Chunk 0 is prepared and submittable before any later chunk is hashed.
void prep_incremental(const RankLayout &L, int li, const std::vector<int64_t> &toks,
                      uint32_t rows, std::vector<uint64_t> &ids,
                      std::vector<uint64_t> &order_out, Phases &ph) {
    const uint64_t t_start = now_ns();
    const uint32_t num_chunks = (rows + CHUNK_ROWS - 1) / CHUNK_ROWS;

    std::vector<BlockDesc> blocks;
    std::vector<uint32_t> block_chunks;
    std::vector<uint32_t> pending(num_chunks, 0), done(num_chunks, 0);
    std::unordered_map<uint64_t, uint32_t> block_index;
    std::vector<Req> reqs;
    std::vector<uint32_t> tmp;
    order_out.clear();
    bool first_recorded = false;

    for (uint32_t c = 0; c < num_chunks; ++c) {
        const uint32_t row_lo = c * CHUNK_ROWS;
        const uint32_t row_hi = std::min(rows, row_lo + CHUNK_ROWS);
        const uint32_t idx_lo = uint32_t(uint64_t(row_lo) * COLS_PER_RANK);
        const uint32_t idx_hi = uint32_t(uint64_t(row_hi) * COLS_PER_RANK);

        uint64_t t = now_ns();
        hash_rows_range(L, li, toks, row_lo, row_hi, ids);
        ph.hash += now_ns() - t;

        t = now_ns();
        reqs.clear();
        reqs.reserve(idx_hi - idx_lo);
        for (uint32_t idx = idx_lo; idx < idx_hi; ++idx) {
            uint64_t row = ids[idx];
            if (row >= L.row_limit[li]) die("row out of range");
            reqs.push_back({row, idx, c});
        }
        ph.build += now_ns() - t;

        t = now_ns();
        std::sort(reqs.begin(), reqs.end(), [](const Req &a, const Req &b) {
            if (a.row != b.row) return a.row < b.row;
            return a.index < b.index;
        });
        ph.sort_req += now_ns() - t;

        t = now_ns();
        std::vector<uint64_t> new_blocks;
        size_t pos = 0;
        while (pos < reqs.size()) {
            const uint64_t block = reqs[pos].row / ROWS_PER_BLOCK;
            const uint32_t req_begin = uint32_t(pos);
            while (pos < reqs.size() && reqs[pos].row / ROWS_PER_BLOCK == block) ++pos;
            auto it = block_index.find(block);
            if (it == block_index.end()) {
                const uint32_t cb = uint32_t(block_chunks.size());
                block_chunks.push_back(c);
                ++pending[c];
                block_index.emplace(block, uint32_t(blocks.size()));
                blocks.push_back({block, req_begin, uint32_t(pos), cb,
                                  uint32_t(block_chunks.size()), c});
                new_blocks.push_back(block);
            } else {
                ++pending[c];   // block already submitted by an earlier chunk
            }
        }
        ph.group += now_ns() - t;

        t = now_ns();
        std::sort(new_blocks.begin(), new_blocks.end());
        for (uint64_t b : new_blocks) order_out.push_back(b);
        ph.sort_blk += now_ns() - t;

        if (!first_recorded) {
            ph.first_submittable += now_ns() - t_start;
            first_recorded = true;
        }
    }
    ph.total += now_ns() - t_start;
}

}  // namespace

int main(int argc, char **argv) {
    uint32_t reps = 200;
    if (argc > 1) reps = uint32_t(std::strtoul(argv[1], nullptr, 10));
    if (reps == 0) reps = 1;

    const RankLayout L = make_layout(1);
    std::printf("mc8 Engram gather prep cost -- DEV CPU, NOT the target\n");
    std::printf("rank=1 cols=");
    for (uint32_t j = 0; j < COLS_PER_RANK; ++j) std::printf("%s%u", j ? "," : "", L.col[j]);
    std::printf("\nreps=%u chunk_rows=%u rows_per_block=%u\n", reps, CHUNK_ROWS, ROWS_PER_BLOCK);
    std::printf("no NVMe, no target, no model payload; host-side cost only\n\n");

    const uint32_t step_sizes[2] = {8192u, 512u};
    for (uint32_t si = 0; si < 2; ++si) {
        const uint32_t rows = step_sizes[si];
        const uint32_t num_chunks = (rows + CHUNK_ROWS - 1) / CHUNK_ROWS;
        Rng rng(0xC0FFEEu + rows);
        std::vector<int64_t> toks(size_t(rows) + MAX_NGRAM);
        for (auto &t : toks) t = int64_t(rng.below(COMPRESSED_VOCAB));

        for (int li = 0; li < int(LAYERS); ++li) {
            std::vector<uint64_t> ids(size_t(rows) * COLS_PER_RANK);
            std::vector<uint64_t> ord_src, ord_inc;
            Phases ps, pi;
            uint64_t first_src_min = UINT64_MAX, first_inc_min = UINT64_MAX;
            for (uint32_t r = 0; r < reps; ++r) {
                Phases a, b;
                prep_source(L, li, toks, rows, ids, ord_src, a);
                prep_incremental(L, li, toks, rows, ids, ord_inc, b);
                ps.hash += a.hash; ps.build += a.build; ps.sort_req += a.sort_req;
                ps.group += a.group; ps.sort_blk += a.sort_blk;
                ps.first_submittable += a.first_submittable; ps.total += a.total;
                pi.hash += b.hash; pi.build += b.build; pi.sort_req += b.sort_req;
                pi.group += b.group; pi.sort_blk += b.sort_blk;
                pi.first_submittable += b.first_submittable; pi.total += b.total;
                first_src_min = std::min(first_src_min, a.first_submittable);
                first_inc_min = std::min(first_inc_min, b.first_submittable);
                if (ord_src != ord_inc) die("incremental order differs from source order");
            }
            const double d = double(reps);
            std::printf("rows=%u layer=%d chunks=%u blocks=%zu\n", rows, li, num_chunks, ord_src.size());
            std::printf("  source      per_step_ns: hash=%10.0f build=%9.0f sort_req=%10.0f group=%10.0f sort_blk=%9.0f\n",
                        ps.hash / d, ps.build / d, ps.sort_req / d, ps.group / d, ps.sort_blk / d);
            std::printf("  source      first_submittable_ns mean=%10.0f min=%10" PRIu64 "  total_ns=%10.0f\n",
                        ps.first_submittable / d, first_src_min, ps.total / d);
            std::printf("  incremental per_step_ns: hash=%10.0f build=%9.0f sort_req=%10.0f group=%10.0f sort_blk=%9.0f\n",
                        pi.hash / d, pi.build / d, pi.sort_req / d, pi.group / d, pi.sort_blk / d);
            std::printf("  incremental first_submittable_ns mean=%10.0f min=%10" PRIu64 "  total_ns=%10.0f\n",
                        pi.first_submittable / d, first_inc_min, pi.total / d);
            std::printf("  first_submittable_ratio source/incremental = %.2f\n",
                        pi.first_submittable ? double(ps.first_submittable) / double(pi.first_submittable) : 0.0);
            std::printf("  total_work_ratio      source/incremental = %.3f\n",
                        pi.total ? double(ps.total) / double(pi.total) : 0.0);
            std::printf("  submitted_block_order_identical = yes (asserted every rep)\n\n");
        }
    }
    std::printf("DONE\n");
    return 0;
}