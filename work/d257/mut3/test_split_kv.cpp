// Host checks of the production split plan, caller, index map and row selection.
// The build guard runs with simulated block indices and stubbed row loads.
#include "dist_index.hpp"
#include "runtime_internal.hpp"
#include "pages.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace hmrt;

#define CHECK(expr)                                                              \
    do {                                                                         \
        if (!(expr)) {                                                           \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, \
                         #expr);                                                 \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

namespace {

struct Lane {
    const Lane *owner = nullptr;
    StepPlan plan;
    struct Slot { Captures captures; } slots[2]{};
    const Slot *slot_seq[2] = {slots, slots + 1};
    struct { uint32_t world_size = 3, rank = 0; } cfg;
    bool dist_index = false;
    bool capturing = false;
    uint16_t *tmp_bf16 = nullptr;
    bool cp_capture() const { return capturing; }
};

// Simulate lane zero. Record every gather, including an attempted overrun.
struct { unsigned x; } blockIdx{}, threadIdx{};
unsigned gathers = 0;
void unpack_window_row(const uint8_t *, uint16_t *row, unsigned, unsigned *) {
    row[0] = 1;
}
void gather_latent(const uint8_t *, const uint32_t *, unsigned, unsigned, unsigned group,
                   uint16_t *row, int32_t *map, unsigned slot, unsigned *, bool deferred) {
    CHECK(deferred && group + 1 == slot);
    ++gathers;
    row[0] = uint16_t(slot + 1);
    *map = int32_t(slot);
}
} // namespace

#include "split_host.inc"

namespace {
void check_build_guard() {
    // One window, one dense, two tail rows. Physically back one extra block.
    uint8_t win[kWindowBytes]{};
    uint16_t lo[2 * kHeadDim]{}, hi[3 * kHeadDim]{};
    int32_t map[2]{-1, -1}, tail[3]{-1, -1, -1};
    for (blockIdx.x = 0; blockIdx.x < 5; ++blockIdx.x)
        k_attn_kv_split_build(win, 1, nullptr, nullptr, 0, 0, 1, 2, lo, map, hi, tail, nullptr);
    CHECK(lo[0] == 1 && lo[kHeadDim] == 2 && map[0] == 0 && map[1] == 1);
    CHECK(hi[0] == 3 && hi[kHeadDim] == 4 && tail[0] == 2 && tail[1] == 3);
    CHECK(gathers == 3 && tail[2] == -1 && hi[2 * kHeadDim] == 0);
}

void check_caller() {
    alignas(4) uint16_t scratch[2]{};
    Lane root{};
    root.plan.slots.resize(2);
    root.plan.slots[0].kind = 1;
    root.tmp_bf16 = scratch;
    const Run runs[] = {{0, 0, 4096, 405504, 0}};
    const Run joint[] = {{0, 0, 64, 405504, 0}, {1, 64, 64, 405504, 1}};
    // Inject the post-dispatch gates independently on an otherwise eligible
    // shape, even though graph capture and joint admission also restrict size.
    const auto probe = [&](const Lane &lane, const void *reserved, bool force_multi, unsigned calls,
                           std::span<const Run> batch) {
        unsigned planned = 0;
        ops::SplitKvPlan p{};
        CHECK(caller(lane, batch, reserved, force_multi, planned, p) == HM_ENGINE_OK);
        CHECK(planned == calls);
        if (!p.use) {
            CHECK(!p.layout.usable() && !p.layout.win_span && !p.layout.dense);
            CHECK(!p.layout.split && !p.layout.slots);
        }
        return p.use;
    };
    CHECK(probe(root, nullptr, false, 1, runs));
    CHECK(!probe(root, &root, false, 0, runs));
    CHECK(!probe(root, nullptr, true, 0, runs));
    CHECK(!probe(root, nullptr, false, 0, joint));
    root.tmp_bf16 = scratch + 1;
    CHECK(!probe(root, nullptr, false, 1, runs));
    root.tmp_bf16 = scratch;
    root.plan.slots[0].kind = 0;
    CHECK(!probe(root, nullptr, false, 1, runs));
    root.plan.slots[0].kind = 1;
    Lane second{};
    second.owner = &root;
    second.tmp_bf16 = scratch;
    for (root.cfg.rank = 0; root.cfg.rank < 3; ++root.cfg.rank) {
        root.dist_index = true;
        CHECK(!probe(root, nullptr, false, 1, runs));
        CHECK(probe(second, nullptr, false, 1, runs));
        second.dist_index = true;
        CHECK(!probe(second, nullptr, false, 1, runs));
        second.dist_index = false;
    }
    root.cfg.rank = 0;
    root.cfg.world_size = 2;
    CHECK(probe(root, nullptr, false, 1, runs));
}

void check_caller_layers() {
    alignas(4) uint16_t scratch[2]{};
    Lane root{};
    root.plan.slots.resize(2);
    root.plan.slots[0].kind = 1;
    root.tmp_bf16 = scratch;
    const Run runs[] = {{0, 0, 4096, 405504, 0}};
    constexpr uint32_t p0 = 405504, count = 4096;
    const auto index_source = [](int layer) {
        return layer == 2 || layer == 8 || layer == 14 || layer == 20 || layer == 24 ||
               layer == 28 || layer == 32 || layer == 36;
    };
    const auto probe = [&](const Lane &lane, const void *reserved, int layer, bool stable,
                           unsigned calls) {
        unsigned planned = 0;
        ops::SplitKvPlan p{};
        CHECK(caller(lane, runs, reserved, false, planned, p, layer, stable) == HM_ENGINE_OK);
        CHECK(planned == calls);
        if (!p.use) {
            CHECK(!p.layout.usable() && !p.layout.win_span && !p.layout.dense);
            CHECK(!p.layout.split && !p.layout.slots);
        }
        return p.use;
    };
    const auto want_split = [&](int layer, uint32_t world, uint32_t rank, bool dist) {
        return compress_ratio(layer) == 2 &&
               !(index_source(layer) && dist && world == 3 && rank < 3 &&
                 dist_idx::eligible(dist, world, rank, count, (p0 + count) / 2u,
                                    layer > kCandidateLayer, false, true));
    };
    unsigned mismatches = 0, cases = 0;
    for (uint32_t world : {1u, 2u, 3u})
        for (uint32_t rank = 0; rank < 3; ++rank) {
            if (rank >= world) continue;
            Lane lane = root;
            lane.cfg = {world, rank};
            for (bool dist : {false, true}) {
                lane.dist_index = dist;
                for (int layer = 0; layer < kLayers; ++layer)
                    CHECK(!probe(lane, &lane, layer, false, 0));
                for (int layer = 0; layer < kLayers; ++layer) {
                    const bool want = want_split(layer, world, rank, dist);
                    const unsigned calls = compress_ratio(layer) == 0 ? 0u : 1u;
                    const bool got = probe(lane, nullptr, layer, false, calls);
                    ++cases;
                    if (got != want) {
                        ++mismatches;
                        std::fprintf(stderr,
                                     "guard mismatch world=%u rank=%u dist=%d layer=%d "
                                     "got=%d want=%d\n",
                                     world, rank, int(dist), layer, int(got), int(want));
                    }
                }
            }
        }
    CHECK(mismatches == 0);
    CHECK(cases == 40u * (1u + 2u + 3u) * 2u);
    for (uint32_t world : {1u, 2u, 3u})
        for (uint32_t rank = 0; rank < world; ++rank) {
            Lane lane = root;
            lane.cfg = {world, rank};
            for (bool dist : {false, true}) {
                lane.dist_index = dist;
                for (int layer = 0; layer < kLayers; ++layer) {
                    const bool want = want_split(layer, world, rank, dist);
                    const unsigned calls = compress_ratio(layer) == 0 ? 0u : 1u;
                    CHECK(probe(lane, nullptr, layer, true, calls) == want);
                }
            }
        }
    Lane captured = root;
    captured.cfg = {3, 0};
    captured.dist_index = true;
    captured.capturing = true;
    for (int layer : {2, 8, 14, 15}) CHECK(probe(captured, nullptr, layer, false, 1));
    Lane owner = root;
    owner.cfg = {3, 0};
    owner.dist_index = true;
    Lane second{};
    second.owner = &owner;
    second.plan.slots.resize(2);
    second.plan.slots[0].kind = 1;
    second.tmp_bf16 = scratch;
    second.dist_index = true;
    CHECK(!probe(second, nullptr, 14, false, 1));
    CHECK(probe(second, nullptr, 15, false, 1));
}

struct MeasuredPlan : ops::SplitKvPlan {
    uint64_t batch_rows = 0, split_rows = 0;
    explicit MeasuredPlan(ops::SplitKvRequest q) : SplitKvPlan(ops::split_kv_plan(q)) {
        const auto observed = ops::observe(batch_rows, split_rows, q);
        const auto &l = observed.layout;
        CHECK(use == observed.use && layout.win_span == l.win_span && layout.dense == l.dense &&
              layout.overflow == l.overflow && layout.split == l.split && layout.slots == l.slots);
    }
};

static_assert(kHeadDim == 512, "the row select assumes 512-channel rows");

// A request the split route may accept: ratio two, prefill, aligned scratch.
ops::SplitKvRequest request(uint32_t p0, uint32_t count) {
    ops::SplitKvRequest q{};
    q.p0 = p0;
    q.count = count;
    q.cr = 2;
    q.prefill = true;
    q.scratch_aligned = true;
    return q;
}

// The bank the split build kernel leaves behind: window rows, dense rows, then
// the tail in the second base, every map entry holding the slot of its own row.
enum BankShape {
    kMirror,     // dense map extended over the tail, so the shared route can read it
    kProduction, // the dense map stops at the split; past it nothing was written
    kStale,      // every entry is one in-bank slot from an older layer
};

struct Bank {
    ops::SplitKv layout;
    std::vector<int32_t> map;  /* [0, slots) */
    std::vector<int32_t> tail; /* [0, slots), only [0, overflow) is written */
};

Bank make_bank(const ops::SplitKv &l, BankShape shape) {
    Bank b{l, std::vector<int32_t>(l.slots), std::vector<int32_t>(l.slots)};
    const int32_t poison = int32_t(l.slots + 4096); // outside both banks
    for (uint32_t r = 0; r < l.slots; ++r) {
        int32_t v = int32_t(r);
        if (r >= l.win_span) {
            const uint32_t g = r - l.win_span;
            v = int32_t(g < l.dense ? l.win_span + g : l.split + (g - l.dense));
        }
        if (shape == kProduction && r >= l.split) v = poison;
        if (shape == kStale) v = int32_t(l.slots - 1);
        b.map[r] = v;
    }
    for (uint32_t o = 0; o < l.slots; ++o)
        b.tail[o] = o >= l.overflow ? poison : shape == kStale ? int32_t(l.slots - 1)
                                                               : int32_t(l.split + o);
    return b;
}

enum Pick { kIdentity, kRandom, kReverse, kBoundary, kFuture };

// Causal picks for one row. kFuture is a pick the selector can never emit.
void fill_picks(uint32_t *picks, uint32_t pos, const ops::SplitKv &l, Pick mode) {
    const uint32_t available = (pos + 1) / 2;
    for (uint32_t t = 0; t < uint32_t(kIndexTopK); ++t) {
        uint32_t g = t;
        if (mode == kRandom) g = (pos * 2654435761u + t * 40503u) % std::max(available, 1u);
        else if (mode == kReverse) g = available ? available - 1 - t : 0;
        else if (mode == kBoundary) g = t % 2 ? l.dense - 1 : l.dense;
        else if (mode == kFuture) g = available + t;
        if (mode != kFuture && g >= available) g = available ? available - 1 : 0;
        picks[t] = g;
    }
}

// Every column of every row of every chunk. With a mirrored bank the result is
// also compared with the untouched shared route.
uint64_t columns = 0;
void check_index_map(const ops::SplitKv &l, uint32_t p0, uint32_t count, Pick mode,
                     BankShape shape, bool differential) {
    const Bank bank = make_bank(l, shape);
    const uint32_t w_start = p0 >= uint32_t(kWindow - 1) ? p0 - uint32_t(kWindow - 1) : 0;
    std::vector<uint32_t> picks(size_t(kAttnLongRowBatch) * uint32_t(kIndexTopK));
    for (uint32_t off = 0; off < count;) {
        const LongKvBatch batch(p0 + off, count - off, 2);
        CHECK(batch.rows && batch.rows <= kAttnLongRowBatch);
        CHECK(batch.stride <= uint32_t(kWindow + kIndexTopK));
        for (uint32_t r = 0; r < batch.rows; ++r) {
            const uint32_t pos = batch.pos + r;
            uint32_t *row = picks.data() + size_t(r) * uint32_t(kIndexTopK);
            fill_picks(row, pos, l, mode);
            columns += batch.stride;
            const uint32_t *arg = mode == kIdentity ? nullptr : row;
            for (uint32_t c = 0; c < batch.stride; ++c) {
                const int32_t a = ops::split_kv_index(pos, c, w_start, l.win_span, 2, l.dense, arg,
                                                      bank.map.data(), bank.tail.data());
                if (differential)
                    CHECK(a == ops::shared_kv_index(pos, c, w_start, l.win_span, 2, arg,
                                                    bank.map.data()));
                CHECK(a == -1 || a == ops::kInvalidScale || (a >= 0 && uint32_t(a) < l.slots));
            }
        }
        off += batch.rows;
    }
}

// A malformed scale reaches the consumer only through a column that selects it,
// and a masked column never reads the map at all.
void check_sentinels(const ops::SplitKv &l, uint32_t p0) {
    const uint32_t w_start = p0 >= uint32_t(kWindow - 1) ? p0 - uint32_t(kWindow - 1) : 0;
    const LongKvBatch batch(p0, 4096, 2);
    const uint32_t pos = batch.pos + batch.rows - 1;
    const uint32_t available = (pos + 1) / 2;
    CHECK(available > l.dense + 1 && available - l.dense < l.overflow);
    std::vector<uint32_t> picks(uint32_t(kIndexTopK), 0);
    picks[0] = l.dense - 1;   // last dense group
    picks[1] = l.dense;       // first tail group
    picks[2] = available - 1; // last causal group
    picks[3] = available;     // never emitted by the selector
    Bank bad = make_bank(l, kProduction);
    bad.map[l.win_span + l.dense - 1] = ops::kInvalidScale;
    bad.tail[0] = ops::kInvalidScale;
    bad.tail[available - l.dense] = ops::kInvalidScale;
    unsigned rejects = 0, masked = 0;
    for (uint32_t c = 0; c < batch.stride; ++c) {
        const int32_t v = ops::split_kv_index(pos, c, w_start, l.win_span, 2, l.dense,
                                              picks.data(), bad.map.data(), bad.tail.data());
        if (v == ops::kInvalidScale) ++rejects;
        else if (v == -1) ++masked;
        else CHECK(v >= 0 && uint32_t(v) < l.slots);
    }
    CHECK(rejects == 2);
    CHECK(masked >= 1);
    bad.tail[0] = -1;
    CHECK(ops::split_kv_index(pos, kWindow + 1, w_start, l.win_span, 2, l.dense,
                              picks.data(), bad.map.data(), bad.tail.data()) == -1);
}

// The row select stays inside the bank that owns the slot, and the untouched
// single-base path keeps its original address.
void check_row_map() {
    constexpr uint32_t split = 3, tail = 5;
    std::vector<hm_bf16> cache(size_t(split + 1) * kHeadDim, hm_bf16(0x1111));
    std::fill_n(cache.begin() + size_t(split) * kHeadDim, kHeadDim, hm_bf16(0x3333));
    std::vector<hm_bf16> hi(size_t(tail) * kHeadDim, hm_bf16(0x2222));
    for (uint32_t k = 0; k < split + tail; ++k) {
        const hm_bf16 *row = hm::attention_row<true>(cache.data(), hi.data(), split, int(k));
        if (k < split) CHECK(row == cache.data() + size_t(k) * kHeadDim && row[0] == 0x1111);
        else CHECK(row == hi.data() + size_t(k - split) * kHeadDim && row[0] == 0x2222);
    }
    std::vector<hm_bf16> single(8 * size_t(kHeadDim), hm_bf16(0x4444));
    hi.resize(single.size());
    for (int k = 0; k < 8; ++k)
        CHECK(hm::attention_row<false>(single.data(), hi.data(), split, k) ==
              single.data() + size_t(k) * kHeadDim);
    for (int k = 0; k < 8; ++k)
        CHECK(hm::attention_row<false>(single.data(), nullptr, split, k) ==
              single.data() + size_t(k) * kHeadDim);
}

// The production validator bounds every intermediate index by the bank size.
void check_validator() {
    const int32_t indices[] = {0, 1, -1, -2, -3, 5, 6, INT32_MIN};
    const int expected[] = {0, 1, -1, -2, -2, 5, -2, -2};
    hm_attention p{};
    p.indices = indices;
    p.width = 8;
    p.n = 6;
    p.m = 1;
    for (unsigned i = 0; i < 8; ++i) CHECK(hm::attention_index(p, 0, i) == expected[i]);
}

void check_plan() {
    // The 4096-token chunk that ends at 409600 in the default schedule.
    const MeasuredPlan golden(request(405504, 4096));
    CHECK(golden.use && golden.layout.usable());
    CHECK(golden.layout.win_span == 4223 && golden.layout.dense == 159777 &&
          golden.layout.overflow == 45023 && golden.layout.split == kSoloKvWidth &&
          golden.layout.slots == 209023);
    CHECK(golden.batch_rows == 2109376 && golden.split_rows == 209023);
    CHECK(golden.layout.dense <= kSoloKvWidth - golden.layout.win_span);
    CHECK(golden.layout.slots - golden.layout.split == golden.layout.overflow);
    const size_t rows_bytes = size_t(golden.layout.overflow) * kHeadDim * sizeof(hm_bf16);
    CHECK(rows_bytes % alignof(int32_t) == 0);
    CHECK(rows_bytes + size_t(golden.layout.overflow) * sizeof(int32_t) <= kTmpBf16Bytes);

    // One excluded flag at a time, on a shape that otherwise qualifies.
    const auto rejects = [](void (*mutate)(ops::SplitKvRequest &)) {
        ops::SplitKvRequest q = request(405504, 4096);
        mutate(q);
        const MeasuredPlan p(q);
        CHECK(!p.use && !p.layout.usable() && !p.batch_rows && !p.split_rows);
    };
    rejects([](ops::SplitKvRequest &q) { q.distributed = true; });
    rejects([](ops::SplitKvRequest &q) { q.selected = true; });
    rejects([](ops::SplitKvRequest &q) { q.prefill = false; });
    rejects([](ops::SplitKvRequest &q) { q.scratch_aligned = false; });

    // Short calls, oversized calls and wrapped positions never even plan a bank.
    const auto unplanned = [](const MeasuredPlan &p) {
        CHECK(!p.use && !p.layout.usable() && !p.batch_rows && !p.split_rows);
    };
    unplanned(MeasuredPlan(request(405504, 0)));
    unplanned(MeasuredPlan(request(405504, 1)));
    unplanned(MeasuredPlan(request(405504, kAttnBatchRows + 1)));
    unplanned(MeasuredPlan(request(HM_CONTEXT_MAX, 2)));
    unplanned(MeasuredPlan(request(UINT32_MAX, UINT32_MAX)));
    for (uint32_t cr : {0u, 1u, 3u}) {
        ops::SplitKvRequest q = request(405504, 4096);
        q.cr = cr;
        unplanned(MeasuredPlan(q));
    }

    // At the 409600-token target the route starts at 801 rows.
    for (uint32_t count = 1; count <= 801; ++count)
        CHECK(ops::split_kv_plan(request(409600, count)).use == (count >= 801));

    // Contract over a bounded sweep: a real overflow and at least a halving.
    for (uint32_t p0 = 0; p0 < 460000; p0 += 4099)
        for (uint32_t count : {2u, 64u, 640u, 1024u, 4096u}) {
            const MeasuredPlan p(request(p0, count));
            CHECK(p.layout.split <= kSoloKvWidth);
            CHECK(p.layout.dense <= kSoloKvWidth - p.layout.win_span);
            if (p.use) CHECK(p.layout.usable() && p.split_rows * ops::kSplitMinGain <= p.batch_rows);
            else if (p.layout.usable()) CHECK(p.split_rows * ops::kSplitMinGain > p.batch_rows);
        }

    // The gate is inclusive at exactly 2x.
    unsigned exact = 0;
    for (uint32_t p0 = 320000; p0 < 340000; ++p0) {
        const MeasuredPlan p(request(p0, 640));
        if (p.layout.usable() && p.split_rows * ops::kSplitMinGain == p.batch_rows) {
            ++exact;
            CHECK(p.use);
        }
    }
    CHECK(exact > 0);

    // Tail capacity and degenerate layouts.
    const ops::SplitKv fits = ops::split_kv_layout(1, kSoloKvWidth - 1 + 65280);
    CHECK(fits.usable() && fits.overflow == 65280 && fits.split == kSoloKvWidth);
    const ops::SplitKv over = ops::split_kv_layout(1, kSoloKvWidth - 1 + 65281);
    CHECK(!over.usable() && !over.slots && !over.split && !over.dense);
    CHECK(!ops::split_kv_layout(0, 10).usable());
    CHECK(!ops::split_kv_layout(kSoloKvWidth + 1, 10).usable());
    CHECK(!ops::split_kv_layout(10, UINT32_MAX - 9).usable());
    CHECK(!ops::split_kv_layout(128, 64).usable());
}

} // namespace

int main() {
    check_plan();
    check_caller();
    check_caller_layers();
    check_build_guard();
    const ops::SplitKv layout = ops::split_kv_plan(request(405504, 4096)).layout;
    for (Pick mode : {kIdentity, kRandom, kReverse, kBoundary, kFuture})
        check_index_map(layout, 405504, 4096, mode, kMirror, true);
    check_index_map(layout, 405504, 4096, kRandom, kStale, true);
    for (Pick mode : {kRandom, kBoundary})
        check_index_map(layout, 405504, 4096, mode, kProduction, false);
    check_sentinels(layout, 405504);
    check_row_map();
    check_validator();
    CHECK(columns == 20971520);
    std::printf("test_split_kv: columns=%llu gathers=%u passed\n",
                static_cast<unsigned long long>(columns), gathers);
    return 0;
}
