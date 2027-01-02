#include "runtime_internal.hpp"
#include "dist_index.hpp"
#include "schedule.cpp"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <array>
#include <algorithm>
#include <cstring>
using namespace hmrt;
#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #expr); std::exit(1); } } while (0)
static void test_yoco_boundaries() {
    static_assert(kCompactIndexLayer > kCandidateLayer);
    static_assert(is_index_source(kCompactIndexLayer));
    int expected_compact = kLayers;
    for (int layer = 0; layer < kLayers; ++layer) {
        bool mapped = false;
        for (int source : kIndexSources) mapped = mapped || layer == source;
        CHECK(is_index_source(layer) == mapped);
        if (layer > kCandidateLayer && mapped && layer < expected_compact)
            expected_compact = layer;
    }
    CHECK(kCompactIndexLayer == expected_compact);
    CHECK(kCompactIndexLayer > kCandidateLayer && kCompactIndexLayer < kLayers);
    StepPlan base;
    base.slots.resize(1);
    base.slots[0].kind = 1;
    base.slots[0].late_flags = HM_STEP_LATE_FLAG_SKIP_LATE_LAYERS;
    base.slots[0].total_prompt_tokens = 4096;
    base.rows.resize(4096);
    for (unsigned i = 0; i < base.rows.size(); ++i) base.rows[i].abs_pos = i;
    {
        YocoPlan plan(base, 0, 0, true);
        CHECK(plan.active());
        const unsigned first = YocoPlan::begin(kCompactIndexLayer, 4096);
        CHECK(first > 0 && first < 4096);
        for (int layer : kIndexSources) {
            if (layer <= kCompactIndexLayer) continue;
            CHECK(YocoPlan::begin(unsigned(layer), 4096) > first);
        }
        CHECK(!plan.late_dead(0, 0));
        CHECK(plan.late_dead(0, first));
        CHECK(!plan.late_dead(0, first + 1));
        CHECK(plan.late_dead(first - 1, 1));
        CHECK(!plan.late_dead(first, 1));
        CHECK(!plan.late_dead(4095, 1));
        CHECK(!plan.late_dead(4095, 2));
        CHECK(plan.late_dead(4096, 1));
        CHECK(plan.late_dead(4096, 64));
    }
    {
        StepPlan p;
        p.slots.resize(1);
        p.slots[0].kind = 1;
        p.slots[0].late_flags = HM_STEP_LATE_FLAG_SKIP_LATE_LAYERS;
        p.slots[0].total_prompt_tokens = 8192;
        p.rows.resize(8192);
        for (unsigned i = 0; i < p.rows.size(); ++i) p.rows[i].abs_pos = i;
        PrefixCuts cuts{};
        cuts[0] = 2048;
        cuts[1] = 1024;
        constexpr unsigned start = 100;
        YocoPlan plan(p, start, 4096, true, cuts);
        CHECK(plan.active());
        const unsigned dead_lo = 4096u - start;
        const unsigned dead_hi = YocoPlan::begin(kCompactIndexLayer, 8192) - start;
        CHECK(dead_hi > dead_lo);
        CHECK(plan.late_dead(dead_lo, dead_hi - dead_lo));
        CHECK(!plan.late_dead(dead_lo - 1, 2));
        CHECK(!plan.late_dead(dead_lo - 1, 1));
        CHECK(plan.late_dead(dead_lo, 1));
        CHECK(plan.late_dead(dead_hi - 1, 1));
        CHECK(!plan.late_dead(dead_hi, 1));
        CHECK(!plan.late_dead(dead_hi - 1, 2));
        const unsigned end_rel = 8192u - start;
        CHECK(!plan.late_dead(end_rel - 1, 1));
        CHECK(!plan.late_dead(end_rel - 1, 2));
        CHECK(plan.late_dead(end_rel, 64));
        CHECK(!plan.late_dead(0, dead_lo));
        CHECK(!plan.late_dead(0, 0));
    }
    {
        StepPlan p = base;
        p.rows[0].flags = 2;
        YocoPlan plan(p, 0, 0, true);
        CHECK(plan.active());
        const unsigned first = YocoPlan::begin(kCompactIndexLayer, 4096);
        CHECK(!plan.late_dead(0, 1));
        CHECK(plan.late_dead(1, first - 1));
        CHECK(!plan.late_dead(0, 2));
    }
    {
        StepPlan p = base;
        PrefixCuts ignored{};
        ignored[0] = 128;
        ignored[1] = 256;
        YocoPlan plan(p, 1024, 1024, true, ignored);
        CHECK(plan.active());
        const unsigned rel = YocoPlan::begin(kCompactIndexLayer, 4096) - 1024u;
        CHECK(rel > 0);
        CHECK(plan.late_dead(0, rel));
        CHECK(!plan.late_dead(0, rel + 1));
    }
    auto check_property = [](const StepPlan &plan_in, unsigned start, unsigned prefix,
                             const PrefixCuts &cuts, unsigned rows) {
        YocoPlan plan(plan_in, start, prefix, true, cuts);
        CHECK(plan.active());
        std::vector<unsigned char> live(rows, 0);
        for (int layer : kIndexSources) {
            if (layer <= kCandidateLayer) continue;
            CHECK(layer >= kCompactIndexLayer);
            for (auto span : plan.spans(unsigned(layer), 0, rows))
                if (!span.kv_only)
                    for (unsigned r = span.first; r < span.first + span.count; ++r) live[r] = 1;
        }
        std::vector<unsigned> prefix_live(rows + 1, 0);
        for (unsigned r = 0; r < rows; ++r) prefix_live[r + 1] = prefix_live[r] + live[r];
        for (unsigned r = 0; r < rows; ++r)
            CHECK(plan.late_dead(r, 1) == (live[r] == 0));
        for (unsigned count : {2u, 127u, 128u, 129u, 2048u, 4096u}) {
            if (count > rows) continue;
            for (unsigned r = 0; r + count <= rows; ++r) {
                const bool any_live = prefix_live[r + count] != prefix_live[r];
                CHECK(plan.late_dead(r, count) == !any_live);
            }
        }
        CHECK(!plan.late_dead(0, 0));
    };
    check_property(base, 0, 0, PrefixCuts{}, 4096);
    {
        StepPlan p = base;
        p.slots[0].total_prompt_tokens = 8192;
        p.rows.resize(8192);
        for (unsigned i = 0; i < p.rows.size(); ++i) p.rows[i].abs_pos = i;
        PrefixCuts cuts{};
        cuts[0] = 2048;
        cuts[1] = 1024;
        check_property(p, 100, 4096, cuts, 8192);
    }
}

static void test_yoco_adverse() {
    StepPlan good;
    good.slots.resize(1);
    good.slots[0].kind = 1;
    good.slots[0].late_flags = HM_STEP_LATE_FLAG_SKIP_LATE_LAYERS;
    good.slots[0].total_prompt_tokens = 4096;
    good.rows.resize(4096);
    const PrefixCuts no_cuts{};
    auto rejected = [](const StepPlan &plan, unsigned start, unsigned prefix, bool enabled,
                       const PrefixCuts &cuts) {
        YocoPlan y(plan, start, prefix, enabled, cuts);
        CHECK(!y.active());
        CHECK(!y.late_dead(0, 0));
        CHECK(!y.late_dead(0, 1));
        CHECK(!y.late_dead(0, 4096));
    };
    rejected(good, 0, 0, false, no_cuts);
    {
        auto p = good;
        p.slots.clear();
        rejected(p, 0, 0, true, no_cuts);
    }
    {
        auto p = good;
        p.slots.emplace_back();
        rejected(p, 0, 0, true, no_cuts);
    }
    for (uint32_t kind : {0u, 2u, 3u}) {
        auto p = good;
        p.slots[0].kind = uint8_t(kind);
        rejected(p, 0, 0, true, no_cuts);
    }
    {
        auto p = good;
        p.slots[0].total_prompt_tokens = 0;
        rejected(p, 0, 0, true, no_cuts);
    }
    {
        auto p = good;
        p.slots[0].late_flags = 0;
        rejected(p, 0, 0, true, no_cuts);
    }
    {
        auto p = good;
        p.spec_verify = 1;
        rejected(p, 0, 0, true, no_cuts);
    }
    {
        auto p = good;
        p.n_image_rows = 1;
        rejected(p, 0, 0, true, no_cuts);
    }
    for (uint32_t kind : {1u, 4u}) {
        auto p = good;
        p.rows[kind == 1u ? 0 : p.rows.size() - 1].kind = kind;
        rejected(p, 0, 0, true, no_cuts);
    }
    PrefixCuts cuts{};
    for (unsigned i = 0; i < cuts.size(); ++i) cuts[i] = (i + 1u) * 128u;
    auto with_emits = [&](unsigned n) {
        auto p = good;
        for (unsigned i = 0; i < n; ++i) {
            p.rows[i].flags = 2;
            p.rows[i].abs_pos = i;
        }
        return p;
    };
    {
        auto p = with_emits(2);
        YocoPlan y(p, 0, 0, true, cuts);
        CHECK(y.active());
    }
    {
        auto p = with_emits(3);
        rejected(p, 0, 0, true, cuts);
    }
    {
        auto p = with_emits(1);
        YocoPlan y(p, 0, 1024, true, cuts);
        CHECK(y.active());
    }
    {
        auto p = with_emits(2);
        rejected(p, 0, 1024, true, cuts);
    }
}

static void test_dist_index_helpers() {
    using namespace dist_idx;
    static_assert(kCandidateBlocks == kTopBlocks, "dead-block stride must match validator");
    static_assert(size_t(kBlockStageRows) >= per_rank_cap(true));
    static_assert(size_t(kBlockStageRows) * kTopBlocks <= kPeerSlotWords);
    for (bool candidates : {false, true}) {
        const size_t sw = stride_words(candidates);
        const uint32_t rows = 4;
        const size_t total = size_t(rows) * sw;
        std::vector<uint32_t> tokens(size_t(rows) * kTopTokens);
        std::vector<uint32_t> blocks(size_t(rows) * kTopBlocks);
        for (uint32_t i = 0; i < rows; ++i) {
            for (uint32_t j = 0; j < kTopTokens; ++j)
                tokens[size_t(i) * kTopTokens + j] = i * 1000u + j;
            for (uint32_t j = 0; j < kTopBlocks; ++j)
                blocks[size_t(i) * kTopBlocks + j] = i * 4096u + j;
        }
        std::vector<uint32_t> packed(total, 0);
        CHECK(pack_frame(candidates, 0u, rows, tokens.data(),
                         candidates ? blocks.data() : nullptr, packed.data(), packed.size()));
        std::vector<uint32_t> frame(total + 3, 0xcafef00du);
        for (uint32_t i = 0; i < rows; ++i) {
            const size_t off = size_t(i) * sw;
            frame[off] = 0xa5a5a5a5u;
            for (size_t j = 1; j < sw; ++j) frame[off + j] = packed[off + j];
        }
        const std::vector<uint32_t> before = frame;
        CHECK(stamp_frame_status(candidates, rows, frame.data(), frame.size()));
        CHECK(std::equal(frame.begin(), frame.begin() + total, packed.begin()));
        for (size_t i = total; i < frame.size(); ++i) CHECK(frame[i] == 0xcafef00du);
        for (uint32_t i = 0; i < rows; ++i)
            for (size_t j = 1; j < sw; ++j)
                CHECK(frame[size_t(i) * sw + j] == before[size_t(i) * sw + j]);
        auto exact_frame = before;
        CHECK(stamp_frame_status(candidates, rows, exact_frame.data(), total));
        CHECK(std::equal(exact_frame.begin(), exact_frame.end(), frame.begin()));
        auto short_frame = frame;
        CHECK(!stamp_frame_status(candidates, rows, short_frame.data(), total - 1));
        CHECK(short_frame == frame);
        CHECK(!stamp_frame_status(candidates, rows, nullptr, total));
        std::array<uint32_t, 1> tiny{0x12345678u};
        CHECK(!stamp_frame_status(candidates, 1u, tiny.data(), 0));
        CHECK(tiny[0] == 0x12345678u);
        std::array<uint32_t, 3> empty{0x11111111u, 0x22222222u, 0x33333333u};
        CHECK(stamp_frame_status(candidates, 0u, empty.data(), empty.size()));
        CHECK(empty[0] == 0u && empty[1] == 0x22222222u && empty[2] == 0x33333333u);
        CHECK(!stamp_frame_status(candidates, 0u, empty.data(), 0));
        CHECK(empty[0] == 0u);
    }
    uint32_t word = 0x55555555u;
    CHECK(!stamp_frame_status(true, UINT32_MAX, &word, 1));
    CHECK(word == 0x55555555u);
    auto fill_valid = [](uint32_t *out, uint32_t len) {
        std::fill_n(out, kTopBlocks, kPad);
        const uint32_t n_blocks = (len + 7u) / 8u;
        if (!len) return;
        if (n_blocks <= kTopBlocks) {
            for (uint32_t i = 0; i < n_blocks; ++i) out[i] = i;
        } else {
            for (uint32_t i = 0; i + 1u < kTopBlocks; ++i) out[i] = i;
            out[kTopBlocks - 1u] = n_blocks - 1u;
        }
    };
    std::vector<uint32_t> scratch(kTopBlocks, kPad);
    for (uint32_t len : {0u, 1u, 7u, 8u, 9u, 16u, 17u, 16384u, 16385u, 20000u}) {
        fill_valid(scratch.data(), len);
        CHECK(validate_block_list(scratch.data(), len));
    }
    auto bad = scratch;
    fill_valid(bad.data(), 9u);
    std::swap(bad[0], bad[1]);
    CHECK(!validate_block_list(bad.data(), 9u));
    fill_valid(bad.data(), 17u);
    bad[1] = bad[0];
    CHECK(!validate_block_list(bad.data(), 17u));
    fill_valid(bad.data(), 17u);
    bad[2] = 3u;
    CHECK(!validate_block_list(bad.data(), 17u));
    fill_valid(bad.data(), 8u);
    bad[1] = 0u;
    CHECK(!validate_block_list(bad.data(), 8u));
    fill_valid(bad.data(), 0u);
    bad[kTopBlocks - 1u] = 0u;
    CHECK(!validate_block_list(bad.data(), 0u));
    const uint32_t pin_len = 8u * kTopBlocks + 8u;
    fill_valid(bad.data(), pin_len);
    CHECK(validate_block_list(bad.data(), pin_len));
    bad[kTopBlocks - 1u] = kTopBlocks - 1u;
    CHECK(!validate_block_list(bad.data(), pin_len));
    const uint32_t rows = 2u * kBlockStageRows + 3u;
    const uint32_t row_lo = 7u;
    std::vector<uint32_t> all_blocks(size_t(rows) * kTopBlocks);
    std::vector<uint32_t> lengths(size_t(row_lo) + rows, 0u);
    for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t len = r % 5u == 0 ? 0u : r % 3u == 0 ? pin_len : 1u + (r % 31u) * 8u;
        fill_valid(all_blocks.data() + size_t(r) * kTopBlocks, len);
        lengths[row_lo + r] = len;
    }
    auto sliced = [&](const std::vector<uint32_t> &blocks_in) {
        uint32_t status = 0;
        std::vector<uint32_t> stage(size_t(kBlockStageRows) * kTopBlocks, 0u);
        for (uint32_t done = 0; done < rows && !status;) {
            const uint32_t m = std::min(kBlockStageRows, rows - done);
            CHECK(size_t(m) * kTopBlocks <= kPeerSlotWords);
            CHECK(size_t(m) * kTopBlocks <= stage.size());
            std::memcpy(stage.data(), blocks_in.data() + size_t(done) * kTopBlocks,
                        size_t(m) * kTopBlocks * sizeof(uint32_t));
            for (uint32_t i = 0; i < m && !status; ++i)
                if (!validate_block_list(stage.data() + size_t(i) * kTopBlocks,
                                         lengths[row_lo + done + i]))
                    status |= kStatusProtocol;
            done += m;
        }
        return status;
    };
    auto full = [&](const std::vector<uint32_t> &blocks_in) {
        uint32_t status = 0;
        for (uint32_t r = 0; r < rows; ++r)
            if (!validate_block_list(blocks_in.data() + size_t(r) * kTopBlocks,
                                     lengths[row_lo + r]))
                status |= kStatusProtocol;
        return status;
    };
    CHECK(sliced(all_blocks) == 0u);
    CHECK(full(all_blocks) == 0u);
    for (uint32_t target : {0u, kBlockStageRows, kBlockStageRows + 1u, rows - 1u}) {
        auto corrupted = all_blocks;
        corrupted[size_t(target) * kTopBlocks] = kTopBlocks;
        CHECK(sliced(corrupted) == kStatusProtocol);
        CHECK(full(corrupted) == kStatusProtocol);
    }
    {
        ChunkPlan cp{};
        CHECK(build_chunk_plan(1u, false, 0u, kDefaultWireCapBytes, cp));
        std::vector<uint32_t> wire_words(cp.total_bytes / sizeof(uint32_t), 0u);
        const auto *wire = reinterpret_cast<const uint8_t *>(wire_words.data());
        uint32_t lens[1] = {4u};
        auto *frame0 = wire_words.data() + cp.byte_offsets[0] / sizeof(uint32_t);
        for (uint32_t j = 0; j < kTopTokens; ++j) frame0[1u + j] = j < 4u ? j : kPad;
        CHECK(stamp_frame_status(false, 1u, frame0, cp.byte_lengths[0] / sizeof(uint32_t)));
        for (uint32_t r = 1u; r < kWorldSize; ++r) {
            CHECK(cp.byte_lengths[r] == sizeof(uint32_t));
            auto *empty = wire_words.data() + cp.byte_offsets[r] / sizeof(uint32_t);
            CHECK(stamp_frame_status(false, 0u, empty, 1u));
        }
        PeerOut peers[2]{};
        CHECK(validate_chunk_frames(false, 0u, lens, cp, wire, cp.total_bytes, peers) == 0u);
        wire_words[cp.byte_offsets[2] / sizeof(uint32_t)] = kStatusProtocol;
        CHECK(validate_chunk_frames(false, 0u, lens, cp, wire, cp.total_bytes, peers) ==
              kStatusProtocol);
    }
}


int main() {
    test_yoco_boundaries();
    test_yoco_adverse();
    test_dist_index_helpers();
    std::printf("yoco_boundaries_adverse_helpers: PASS\n");
    return 0;
}
