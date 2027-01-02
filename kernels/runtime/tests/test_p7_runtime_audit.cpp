// Independent A2/A3 audit for the P7 runtime prefill slices.
//
// Exercises the real p7 runtime helpers (runtime_internal.hpp, schedule.cpp,
// workspace.cpp) without a HIP device. Build against a P7-patched tree, e.g.:
//
//   P=/path/to/live-2412/p7run17/src/kernels
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -ffp-contract=off
//       -I$P/runtime/src -I$P/runtime/include -I$P/include
//       -I$P/hip -I$P/transport/include
//       kernels/runtime/tests/test_p7_runtime_audit.cpp
//       $P/runtime/src/schedule.cpp $P/runtime/src/workspace.cpp
//       -o /tmp/test_p7_runtime_audit
//
// The test intentionally supplies the two kernel-archive scratch-size queries
// from the frozen formulas in linear.hip/grouped.hpp, so it links without
// pulling in the HIP runtime. The two empty destructor definitions only satisfy
// Engine's unused CP-program/Engram-prefetch members for this host-only check.

#include "runtime_internal.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

using namespace hmrt;

namespace hmrt {
struct CpProgram::MemoryOps {};
CpProgram::~CpProgram() {}
void EngramPrefetch::stop() {}
} // namespace hmrt

static int g_checks = 0;
static int g_failures = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        ++g_checks;                                                              \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #cond);         \
            ++g_failures;                                                        \
        }                                                                        \
    } while (0)

namespace {

size_t ref_tile_capacity(unsigned m, unsigned experts) {
    // grouped.hpp: tile_capacity()
    if (6 * m <= 16 * experts) {
        const unsigned active = std::min(6 * m, experts);
        return active + (6 * m - active) / 16;
    }
    const unsigned dense = experts + (6 * m + 31) / 32;
    return std::max(2 * experts, dense);
}

} // namespace

extern "C" size_t hm_moe_grouped_scratch_bytes(uint32_t m, uint32_t k, uint32_t h,
                                                uint32_t experts) {
    // linear.hip: hm_moe_grouped_scratch_bytes()
    if (!m || m > 65535 || !k || k % 32 || k > 65536 || !h || h % 32 || h > 65536 ||
        experts < 6 || experts > 512)
        return 0;
    return size_t(m) * (2 * (6 * k + 7 * h) + 4 * (7 * (h / 32) + 7)) + sizeof(unsigned) +
           ref_tile_capacity(m, experts) * 12u /* sizeof(hm::ExpertTile) */;
}

extern "C" size_t hm_moe_decode_dedup_scratch_bytes(uint32_t m, uint32_t k, uint32_t h,
                                                     uint32_t experts, uint32_t topk) {
    // linear.hip: hm_moe_decode_dedup_scratch_bytes() with the two
    // DecodeSchedule sizes from grouped.hpp (alignas(16)).
    if (!m || m > 64 || !topk || topk > 8 || experts < topk || experts > 512 || !k ||
        k % 32 || k > 65536 || !h || h % 32 || h > 65536)
        return 0;
    const size_t schedule = m <= 16 ? 9296u : 135440u;
    const size_t jobs = size_t(m) * (topk + 1);
    return schedule + jobs * k * sizeof(hm_bf16) +
           (jobs * h + size_t(m) * k) / 32 * 68u; // HM_GROUP_BYTES
}

namespace {

ProjectionSlice expected_prompt_slice(uint32_t total, uint32_t pos) {
    if (pos >= total) return {};
    const uint32_t offset = pos % kAttnBatchRows;
    const uint32_t block_start = pos - offset;
    return {std::min<uint32_t>(kAttnBatchRows, total - block_start), offset};
}

StepPlan make_prompt_plan(uint32_t total, uint32_t p0, uint32_t rows,
                          uint32_t slot_index = 0, uint8_t slot_kind = 1) {
    StepPlan p;
    p.slots.resize(slot_index + 1);
    for (auto &s : p.slots) s.kind = 0;
    p.slots[slot_index].kind = slot_kind;
    p.slots[slot_index].total_prompt_tokens = total;
    p.rows.resize(rows);
    for (uint32_t i = 0; i < rows; ++i) {
        p.rows[i].slot_index = slot_index;
        p.rows[i].abs_pos = p0 + i;
    }
    return p;
}

void test_prompt_slices() {
    const uint32_t totals[] = {1u, 2u, 17u, 255u, 256u, 257u, 4095u, 4096u, 4097u,
                               8192u, 8193u, 16384u, 65535u, 65536u, 65537u, 69631u,
                               69632u, 69650u, 1048575u, 1048576u};
    for (uint32_t total : totals) {
        uint32_t block_starts[4] = {};
        unsigned blocks = 0;
        block_starts[blocks++] = 0;
        if (total > 4096) block_starts[blocks++] = 4096;
        if (total > 8192) block_starts[blocks++] = (total - 1) / 4096 * 4096;
        if (total > 12288) block_starts[blocks++] = ((total - 1) / 4096 - 1) * 4096;
        for (unsigned bi = 0; bi < blocks; ++bi) {
            const uint32_t start = block_starts[bi];
            if (start >= total) continue;
            const uint32_t limit = std::min<uint32_t>(4096, total - start);
            for (uint32_t off = 0; off < limit; ++off) {
                const auto got = prompt_slice(
                    SlotMeta{0, 0, 0, 1, 0, {}, {}, total, 0, 0}, start + off);
                const auto want = expected_prompt_slice(total, start + off);
                CHECK(got.original == want.original && got.offset == want.offset);
                if (got.original) {
                    CHECK(got.offset < got.original);
                    CHECK(got.original <= 4096);
                }
            }
        }
        CHECK(!prompt_slice(SlotMeta{0, 0, 0, 1, 0, {}, {}, total, 0, 0}, total).original);
        CHECK(!prompt_slice(SlotMeta{0, 0, 0, 0, 0, {}, {}, total, 0, 0}, 0).original);
    }

    // prompt_shape must be identical to a direct prompt_slice only when the
    // whole requested span fits in that canonical slice; otherwise fallback.
    Engine e;
    PipeState pipe;
    for (uint32_t total : {4096u, 4097u, 8192u, 65536u, 69650u, 1048576u}) {
        for (uint32_t p0 : {0u, 1u, 255u, 4095u, 4096u, 4097u,
                            total > 8192 ? 65536u : 0u}) {
            if (p0 >= total) continue;
            const uint32_t max_rows = std::min<uint32_t>(8192, total - p0);
            e.plan = make_prompt_plan(total, p0, std::min<uint32_t>(max_rows, 8192));
            for (uint32_t base : {0u, 1u, 17u, 255u, 4095u, 4096u}) {
                if (base >= e.plan.rows.size()) continue;
                const uint32_t abs = p0 + base;
                const auto slice = expected_prompt_slice(total, abs);
                for (uint32_t rows : {1u, 16u, 17u, 64u, 65u, 256u, 4096u}) {
                    if (base + rows > e.plan.rows.size()) continue;
                    const ProjectionSlice fallback{rows, 0};
                    const auto got = prompt_shape(e, base, rows, fallback);
                    ProjectionSlice want{};
                    if (slice.original && rows <= slice.original - slice.offset) want = slice;
                    else want = fallback;
                    CHECK(got.original == want.original && got.offset == want.offset);
                }
            }
            // The dual-lane pipe fallback is only reached when the canonical
            // slice is not valid for the whole span.
            e.pipe = &pipe;
            if (e.plan.rows.size() <= kAttnBatchRows) {
                for (uint32_t base : {0u, 1u, 17u, 128u}) {
                    if (base >= e.plan.rows.size()) continue;
                    const uint32_t rows = std::min<uint32_t>(32, e.plan.rows.size() - base);
                    const auto abs = p0 + base;
                    const auto slice = expected_prompt_slice(total, abs);
                    ProjectionSlice want;
                    if (slice.original && rows <= slice.original - slice.offset) want = slice;
                    else want = {unsigned(e.plan.rows.size()), base};
                    const auto got = prompt_shape(e, base, rows, {rows, 0});
                    CHECK(got.original == want.original && got.offset == want.offset);
                }
            }
            e.pipe = nullptr;
        }
    }
    // An empty plan/base past the plan end returns the supplied fallback.
    e.plan = make_prompt_plan(4096, 0, 8);
    e.plan.rows.clear();
    CHECK(prompt_shape(e, 0, 1, {1, 0}).original == 1);
    CHECK(!prompt_shape(e, 0, 1, {}).original);
}

void check_single_partition(uint32_t total, uint32_t p0, uint32_t rows, bool dual) {
    StepPlan p = make_prompt_plan(total, p0, rows);
    Run run{0, 0, rows, p0, 0};
    const auto pair = prompt_partition(p, {&run, 1}, rows, dual);
    if (!pair.ordered) {
        CHECK(pair.cut > 0 && pair.cut <= rows);
        const auto first = expected_prompt_slice(total, p0);
        CHECK(first.original && pair.cut <= first.original - first.offset);
        if (pair.cut < rows) {
            const auto second = expected_prompt_slice(total, p0 + pair.cut);
            CHECK(second.original && rows - pair.cut <= second.original - second.offset);
        }
    } else {
        uint32_t first = 0, guard = 0;
        while (first < rows && guard++ < 64) {
            const uint32_t stop = prompt_tile_end(p, first);
            CHECK(stop > first && stop - first <= kAttnBatchRows);
            const auto s = expected_prompt_slice(total, p0 + first);
            CHECK(s.original && stop - first <= s.original - s.offset);
            first = stop;
        }
        CHECK(first == rows);
    }
}

void test_partitions() {
    const uint32_t totals[] = {1u, 255u, 256u, 257u, 4095u, 4096u, 4097u,
                               8192u, 8193u, 16384u, 65536u, 65537u, 69650u,
                               1048576u};
    for (uint32_t total : totals) {
        uint32_t bases[4] = {0, 0, 0, 0};
        unsigned nb = 0;
        bases[nb++] = 0;
        if (total > 255) bases[nb++] = 255;
        if (total > 4095) bases[nb++] = (total - 1) / 4096 * 4096;
        bases[nb++] = total > 1 ? total - 1 : 0;
        for (unsigned bi = 0; bi < nb; ++bi) {
            const uint32_t p0 = bases[bi];
            const uint32_t remaining = total - p0;
            const uint32_t left = std::min<uint32_t>(4096 - p0 % 4096, remaining);
            for (uint32_t count : {1u, 16u, 65u, 255u, 256u, 257u, 4095u, 4096u,
                                   4097u, 8192u}) {
                if (count > remaining) continue;
                for (bool dual : {false, true}) {
                    if (dual && count < 2 * kWindow) continue;
                    check_single_partition(total, p0, count, dual);
                }
                // Crossing cases with a partial first slice.
                if (left < count) {
                    for (bool dual : {false, true}) {
                        if (dual && count < 2 * kWindow) continue;
                        check_single_partition(total, p0, count, dual);
                    }
                }
            }
        }
    }
    // Explicit crossing cases at all offsets for a 64K+ total.
    for (uint32_t off = 0; off < 4096; off += 13) {
        const uint32_t total = 69650;
        const uint32_t p0 = 65536 + off;
        const uint32_t left = std::min<uint32_t>(4096 - off, total - p0);
        for (uint32_t rows : {left, std::min<uint32_t>(8192, total - p0)}) {
            if (!rows) continue;
            for (bool dual : {false, true}) {
                if (dual && rows < 2 * kWindow) continue;
                check_single_partition(total, p0, rows, dual);
            }
        }
    }

    // Mixed plan: decoders before and after a prompt, plus a second prompt
    // slot and an oversized non-prompt run. Tiles must cover every row, stay
    // <=4096, never mix a prompt slot with another slot, and never cross a
    // canonical 4096 block for a prompt.
    StepPlan p;
    p.slots.resize(4);
    p.slots[0].kind = 0;
    p.slots[1].kind = 0;
    p.slots[2].kind = 1;
    p.slots[2].total_prompt_tokens = 69650;
    p.slots[3].kind = 1;
    p.slots[3].total_prompt_tokens = 8197;
    std::vector<Run> runs = {
        {0, 0, 3, 0, 0},          {1, 3, 2, 17, 1},       {2, 5, 4100, 4093, 2},
        {3, 4105, 4100, 0, 3},    {0, 8205, 2, 100, 0},   {2, 8207, 7, 8193, 2},
    };
    uint32_t next_row = 0;
    for (auto r : runs) {
        CHECK(r.row0 == next_row);
        for (uint32_t j = 0; j < r.count; ++j) {
            RowPlan rp{};
            rp.slot_index = r.slot_index;
            rp.abs_pos = r.p0 + j;
            p.rows.push_back(rp);
        }
        next_row += r.count;
    }
    const auto pair = prompt_partition(p, runs, next_row, false);
    CHECK(pair.ordered);
    uint32_t first = 0, guard = 0;
    while (first < next_row && guard++ < 128) {
        const uint32_t stop = prompt_tile_end(p, first);
        CHECK(stop > first && stop - first <= 4096);
        const auto &slot = p.slots[p.rows[first].slot_index];
        if (slot.kind == 1) {
            const uint32_t slot_index = p.rows[first].slot_index;
            const uint32_t block = p.rows[first].abs_pos / 4096;
            for (uint32_t r = first; r < stop; ++r) {
                CHECK(p.rows[r].slot_index == slot_index);
                CHECK(p.rows[r].abs_pos / 4096 == block);
            }
        }
        first = stop;
    }
    CHECK(first == next_row);
    // The independent p7 mixed-plan expectations.
    StepPlan q;
    q.slots.resize(4);
    q.slots[0].kind = 0;
    q.slots[2].kind = 1;
    q.slots[2].total_prompt_tokens = 8193;
    q.rows.resize(4108);
    Run mixed[] = {{0, 0, 3, 0, 0}, {1, 3, 2, 17, 1}, {2, 5, 4100, 4093, 2},
                   {3, 4105, 3, 22, 3}};
    for (auto r : mixed)
        for (uint32_t j = 0; j < r.count; ++j) {
            q.rows[r.row0 + j].slot_index = r.slot_index;
            q.rows[r.row0 + j].abs_pos = r.p0 + j;
        }
    CHECK(prompt_partition(q, mixed, 4108, false).ordered);
    unsigned expect_first = 0;
    for (uint32_t stop : {5u, 8u, 4104u, 4105u, 4108u}) {
        CHECK(prompt_tile_end(q, expect_first) == stop);
        expect_first = stop;
    }
    CHECK(prompt_partition(p, runs, next_row, true).ordered);
}

void test_projection_slices() {
    // Every launch is live<=launch<=original and preserves the 16/64 class
    // thresholds that select the native GEMV/WMMA/split-K reduction order.
    for (uint32_t original = 1; original <= 4096; ++original) {
        ProjectionSlice s{original};
        for (uint32_t live = 1; live <= std::min(original, 128u); ++live) {
            const uint32_t dense = s.launch(live, false);
            const uint32_t fp8 = s.launch(live, true);
            CHECK(live <= dense && dense <= original);
            CHECK(live <= fp8 && fp8 <= original);
            CHECK((dense <= 16) == (original <= 16) || live > 16);
            CHECK((fp8 <= 64) == (original <= 64) || live > 64);
        }
    }
    // Tile progression for offsets 0..255 across every width used by p7.
    for (uint32_t offset : {0u, 1u, 63u, 64u, 127u, 128u, 255u, 256u, 511u, 4095u}) {
        for (uint32_t original : {256u, 1024u, 4096u}) {
            if (offset >= original) continue;
            for (uint32_t width : {64u, 256u, 2048u}) {
                ProjectionSlice s{original, offset};
                uint32_t used = 0;
                for (uint32_t i = offset; i < std::min(original, offset + 4096u);) {
                    const auto t = s.tile(i - offset, width);
                    CHECK(t.original > t.offset);
                    CHECK(t.offset < width);
                    const uint32_t step = std::min(t.original - t.offset, original - i);
                    CHECK(step > 0);
                    used += step;
                    i += step;
                    if (used > original) break;
                }
                CHECK(used == std::min(original, offset + 4096u) - offset);
            }
        }
    }
    // The offset-255 Engram first tile is one row. The P7 gate must use the
    // actual previous count (1), not a fixed 256 that would wrap unsigned math.
    for (uint32_t offset : {0u, 1u, 255u, 256u, 257u, 4095u}) {
        for (uint32_t rows : {257u, 300u, 1000u}) {
            if (offset + rows > 4096) continue;
            ProjectionSlice source{4096, offset};
            std::vector<std::pair<uint32_t, uint32_t>> gates;
            uint32_t r0 = 0, previous = 0;
            while (r0 < rows) {
                const auto tile = source.tile(r0, kEngramChunkRows);
                const uint32_t cnt =
                    std::min(tile.original - tile.offset, rows - r0);
                CHECK(cnt > 0);
                if (previous) gates.emplace_back(r0 - previous, previous);
                previous = cnt;
                r0 += cnt;
            }
            if (previous) gates.emplace_back(rows - previous, previous);
            uint32_t covered = 0;
            for (auto [first, count] : gates) {
                CHECK(first == covered && count > 0);
                covered += count;
            }
            CHECK(covered == rows);
            if (offset == 255 && rows > 256) {
                CHECK(!gates.empty() && gates.front().first == 0 &&
                      gates.front().second == 1);
            }
        }
    }
}

void test_memory_layout() {
    struct Case { bool dfly, dual; size_t arena, private_lane, staging; };
    const Case cases[] = {
        {false, false, 4180359424ull, 0ull, 83794432ull},
        {false, true, 4754546688ull, 275607552ull, 94284288ull},
        {true, false, 4232132864ull, 0ull, 83794432ull},
        {true, true, 4806320128ull, 275607552ull, 94284288ull},
    };
    const size_t grouped = 298579712ull;
    for (const auto &c : cases) {
        Engine e;
        e.cfg.kv_pool_bytes = size_t(2048) * HM_KV_PAGE_BYTES;
        e.pingpong = c.dual;
        e.w.layers.resize(c.dfly ? kLayers : kLayers + kMtpLayers);
        for (unsigned i = 0; i < e.w.layers.size(); ++i) {
            auto &l = e.w.layers[i];
            l.experts_count = i < kLayers ? kExperts : kMtpExperts;
            l.experts.resize(l.experts_count + 1);
            l.experts_u2.resize(l.experts_count);
        }
        if (c.dfly) {
            e.w.dfly = std::make_unique<ModelWeights::DflyW>();
            for (auto &l : e.w.dfly->layers) l.experts.resize(kMtpExperts);
        }
        auto bytes = workspace_layout(e);
        CHECK(bytes.arena == c.arena);
        CHECK(bytes.private_lane == c.private_lane);
        CHECK(bytes.grouped == grouped);
        CHECK(bytes.staging == c.staging);
        CHECK(bytes.grouped ==
              ((hm_moe_grouped_scratch_bytes(kMoeGroupedMaxRows, kHidden, kMoeInter / 3,
                                             kExperts) + 255u) & ~size_t(255u)));
        CHECK(hm_moe_grouped_scratch_bytes(4097, kHidden, kMoeInter / 3, kExperts) >
              bytes.grouped);
        for (unsigned m = 1; m <= kMoeGroupedMaxRows; ++m)
            CHECK(hm_moe_grouped_scratch_bytes(m, kHidden, kMoeInter / 3, kExperts) <=
                  bytes.grouped);

        std::vector<uint8_t> ws(bytes.arena);
        e.ws = ws.data();
        if (c.dual) {
            e.lane_b = std::make_unique<Engine>();
            e.lane_b->owner = &e;
        }
        const auto bound = workspace_layout(e);
        CHECK(bound.arena == bytes.arena);
        CHECK(e.grouped_bytes() == grouped);
        CHECK(reinterpret_cast<uint8_t *>(e.moe_grouped_scratch) +
                  (c.dual ? 2u : 1u) * grouped ==
              reinterpret_cast<uint8_t *>(e.moe_dedup_scratch));
        if (c.dual) {
            CHECK(e.lane_b->grouped_bytes() == grouped);
            CHECK(e.lane_b->moe_grouped_scratch ==
                  reinterpret_cast<uint8_t *>(e.moe_grouped_scratch) + grouped);
            CHECK(reinterpret_cast<uint8_t *>(e.lane_b->moe_dedup_scratch) >
                  reinterpret_cast<uint8_t *>(e.moe_dedup_scratch));
        }
        // The grouped scratch is also the padded-projection temporary. Verify
        // the largest p7 FP32/FP8 launch shadow (launch 65) fits with margin.
        auto fits = [&](uint32_t k, uint32_t n, size_t elem) {
            const size_t input = (size_t(65) * k * 2u + 255u) & ~size_t(255u);
            return input + size_t(65) * n * elem <= e.grouped_bytes();
        };
        CHECK(fits(kHidden, kHidden, 2));
        CHECK(fits(kQLora, kHeads * kHeadDim, 2));
        CHECK(fits(2048, 25600, 4)); // Engram
        CHECK(fits(kOGroups * kGroupRows, kOGroups * kOLora, 2)); // WO-A
        CHECK(fits(kVocab, kHidden * 4, 4)); // reserved extreme head shadow
        CHECK(kMoeGroupedMaxRows == 4096 && kAttnBatchRows == 4096);
    }
}

void test_yoco_boundaries() {
    // Active YOCO spans are monotonic and within the requested range; at
    // 64K+ the endpoints, prefix cuts and emitting row all remain 32-bit safe.
    for (uint32_t total : {4096u, 8193u, 65536u, 69650u, 1048576u}) {
        const uint32_t start = total > 8192 ? total - 8192 : 0;
        const uint32_t rows = std::min<uint32_t>(8192, total - start);
        StepPlan p = make_prompt_plan(total, start, rows);
        p.slots[0].late_flags = HM_STEP_LATE_FLAG_SKIP_LATE_LAYERS;
        p.rows.back().flags = 2u; // one emitting row
        PrefixCuts cuts{};
        if (total > 600) {
            cuts[0] = 256;
            cuts[1] = std::min<uint32_t>(2048, total - 128);
        }
        const uint32_t prefix_end = total / 128 * 128;
        YocoPlan y(p, start, prefix_end > start ? prefix_end : 0, true, cuts);
        CHECK(y.active());
        for (unsigned layer = kCandidateLayer + 1; layer < kLayers; ++layer) {
            const auto spans = y.spans(layer, 0, rows);
            uint32_t cursor = 0;
            CHECK(spans.size() > 0);
            for (const auto &span : spans) {
                CHECK(span.count > 0);
                CHECK(span.first >= cursor);
                CHECK(span.first + span.count <= rows);
                cursor = std::max(cursor, span.first + span.count);
            }
        }
        // Chunk/tile the same plan exactly as target_layers would. Each tile's
        // spans must partition the full-step liveness status without loss.
        uint8_t full_status[8192]{};
        auto collect = [&](unsigned layer, unsigned base, unsigned count,
                           uint8_t *status) {
            for (const auto &span : y.spans(layer, base, count))
                for (uint32_t r = span.first; r < span.first + span.count; ++r) {
                    CHECK(r >= base && r < base + count);
                    CHECK(status[r] == 0);
                    status[r] = span.kv_only ? 1 : 2;
                }
        };
        Engine probe;
        probe.plan = p;
        probe.pingpong = true;
        probe.pingpong_min = 2 * kWindow;
        for (unsigned layer = kCandidateLayer + 1; layer < kLayers; ++layer) {
            std::memset(full_status, 0, rows);
            collect(layer, 0, rows, full_status);
            Run run{0, 0, rows, start, 0};
            const auto parts = prompt_partition(p, {&run, 1}, rows,
                                                split_prefill(probe, rows));
            auto check_tile = [&](uint32_t base, uint32_t count) {
                uint8_t tile_status[8192]{};
                collect(layer, base, count, tile_status);
                for (uint32_t r = base; r < base + count; ++r)
                    CHECK(tile_status[r] == full_status[r]);
            };
            if (parts.ordered) {
                uint32_t first = 0, guard = 0;
                while (first < rows && guard++ < 64) {
                    const uint32_t stop = prompt_tile_end(p, first);
                    check_tile(first, stop - first);
                    first = stop;
                }
                CHECK(first == rows);
            } else {
                check_tile(0, parts.cut);
                if (parts.cut < rows) check_tile(parts.cut, rows - parts.cut);
            }
        }
        const auto seeds = y.seeds(rows);
        uint32_t last = 0;
        for (const auto &seed : seeds) {
            CHECK(seed.first >= last);
            CHECK(seed.first + seed.count <= rows);
            last = seed.first + seed.count;
            const auto gaps = y.seed_padding(seed);
            uint32_t gap_cursor = seed.first, gap_rows = 0, live_rows = 0;
            for (const auto &gap : gaps) {
                CHECK(gap.first >= gap_cursor &&
                      gap.first + gap.count <= seed.first + seed.count);
                CHECK(gap.count > 0);
                gap_cursor = gap.first + gap.count;
                gap_rows += gap.count;
            }
            for (const auto &live : y.spans(kLayers - 1, seed.first, seed.count)) {
                if (live.kv_only) continue;
                const uint32_t lo = std::max(live.first, seed.first);
                const uint32_t hi = std::min(live.first + live.count, seed.first + seed.count);
                if (hi > lo) live_rows += hi - lo;
            }
            CHECK(gap_rows + live_rows == seed.count);
        }
    }
    // Mixed multi-slot plans must not activate YOCO.
    StepPlan mixed;
    mixed.slots.resize(2);
    mixed.slots[0].kind = 1;
    mixed.slots[0].late_flags = HM_STEP_LATE_FLAG_SKIP_LATE_LAYERS;
    mixed.slots[0].total_prompt_tokens = 4096;
    mixed.slots[1].kind = 0;
    mixed.rows.resize(8);
    for (auto &r : mixed.rows) r.abs_pos = 0;
    CHECK(!YocoPlan(mixed, 0, 0, true).active());
    // A zero total or absent skip flag also disables late scheduling.
    for (unsigned mode = 0; mode < 3; ++mode) {
        StepPlan p = make_prompt_plan(4096, 0, 8);
        if (mode == 0) p.slots[0].total_prompt_tokens = 0;
        if (mode == 1) p.slots[0].late_flags = 0;
        if (mode == 2) p.spec_verify = 1;
        CHECK(!YocoPlan(p, 0, 0, true).active());
    }
}

} // namespace

int main() {
    test_prompt_slices();
    test_partitions();
    test_projection_slices();
    test_memory_layout();
    test_yoco_boundaries();
    if (g_failures) {
        std::fprintf(stderr, "p7_runtime_audit: %d failures / %d checks\n", g_failures,
                     g_checks);
        return 1;
    }
    std::printf("p7_runtime_audit: %d checks passed\n", g_checks);
    return 0;
}
