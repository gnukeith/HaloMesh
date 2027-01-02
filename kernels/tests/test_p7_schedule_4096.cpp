// Standalone CPU checks for the existing configurable single-lane 4096 path.
//
// Intended opt-in configuration:
//   HALOMESH_PREFILL_PINGPONG=1
//   HALOMESH_PREFILL_PINGPONG_MIN=4097
//
// This exercises the scheduler helpers and preserves the absolute 4096 prompt
// cuts, overlap above 4096, restored-prefix partitioning, Engram staging tile
// boundaries, and every row count in 1..65. No HIP/device calls are made.
#include "runtime_internal.hpp"
#include <cstdio>
#include <cstdlib>
#include <string>

namespace hmrt {
struct CpProgram::MemoryOps {};
CpProgram::~CpProgram() {}
void EngramPrefetch::stop() {}
} // namespace hmrt

using namespace hmrt;

static unsigned checks = 0, failures = 0;
#define CHECK(x) do { \
    ++checks; \
    if (!(x)) { \
        ++failures; \
        std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); \
    } \
} while (0)

static void set_prompt_plan(Engine &e, unsigned total, unsigned pos, unsigned rows,
                            unsigned prefix_id = kNoPrefix, unsigned prefix_target = 0) {
    e.plan = StepPlan{};
    e.plan.slots.resize(1);
    auto &slot = e.plan.slots.front();
    slot.kind = 1;
    slot.pos = pos;
    slot.total_prompt_tokens = total;
    slot.prefix.id = prefix_id;
    slot.prefix.target = prefix_target;
    e.plan.rows.resize(rows);
    for (unsigned i = 0; i < rows; ++i) {
        e.plan.rows[i].slot_index = 0;
        e.plan.rows[i].abs_pos = pos + i;
        e.plan.rows[i].kind = 0;
    }
}

static void test_4096_single_with_configuration() {
    Engine e;
    e.pingpong = true;
    e.pingpong_min = 4097;
    set_prompt_plan(e, 4096, 0, 4096);
    Run run{0, 0, 4096, 0, 0};
    CHECK(!split_prefill(e, 4096));
    const auto part = prompt_partition(e.plan, {&run, 1}, 4096, split_prefill(e, 4096));
    CHECK(!part.ordered && part.cut == 4096);
    // One batch of 4096: target_layers executes one 4096 grouped MoE pass.
    CHECK(part.cut == 4096);
    const auto source = prompt_shape(e, 0, 4096, {4096, 0});
    CHECK(source.original == 4096 && source.offset == 0);
    CHECK(source.original >= e.grouped_min);
    unsigned grouped_calls = 0;
    for (unsigned r0 = 0; r0 < 4096; r0 += kMoeGroupedMaxRows) {
        CHECK(4096 - r0 > 0);
        ++grouped_calls;
    }
    CHECK(grouped_calls == 1);
    // Single-lane ping-pong still enables the Engram overlap/staging path.
    CHECK(e.pingpong && !e.pipe && 4096 > kEngramChunkRows);
    unsigned staged_rows = 0;
    for (unsigned r0 = 0; r0 < 4096; r0 += kEngramChunkRows) {
        const auto tile = source.tile(r0, kEngramChunkRows);
        CHECK(tile.original == kEngramChunkRows && tile.offset == 0);
        staged_rows += tile.original;
    }
    CHECK(staged_rows == 4096);
}

static void test_default_still_splits_4096() {
    Engine e;
    CHECK(e.pingpong && e.pingpong_min == 256);
    set_prompt_plan(e, 4096, 0, 4096);
    Run run{0, 0, 4096, 0, 0};
    CHECK(split_prefill(e, 4096));
    const auto part = prompt_partition(e.plan, {&run, 1}, 4096, true);
    CHECK(!part.ordered && part.cut == 2048);
    CHECK((PrefillSchedule{4096, 2}.count(0) == 2048));
}

static void test_8192_keeps_two_lane_overlap() {
    Engine e;
    e.pingpong = true;
    e.pingpong_min = 4097;
    set_prompt_plan(e, 8192, 0, 8192);
    Run run{0, 0, 8192, 0, 0};
    CHECK(split_prefill(e, 8192));
    const auto part = prompt_partition(e.plan, {&run, 1}, 8192, true);
    CHECK(!part.ordered && part.cut == 4096);
    const PrefillSchedule schedule{8192, 2};
    CHECK(schedule.count(0) == 4096 && schedule.count(1) == 4096);
    CHECK(part.cut == schedule.begin(1));
    // 4097 is the first row count that retains dual-lane overlap.
    set_prompt_plan(e, 4097, 0, 4097);
    Run edge{0, 0, 4097, 0, 0};
    CHECK(split_prefill(e, 4097));
    const auto edge_part = prompt_partition(e.plan, {&edge, 1}, 4097, true);
    CHECK(!edge_part.ordered && edge_part.cut == 4096);
    CHECK(4097 - edge_part.cut == 1);
}

static void test_always_single_option_rejected_for_overlap() {
    Engine e;
    e.pingpong = false;
    e.pingpong_min = 256;
    set_prompt_plan(e, 8192, 0, 8192);
    Run run{0, 0, 8192, 0, 0};
    CHECK(!split_prefill(e, 8192));
    const auto part = prompt_partition(e.plan, {&run, 1}, 8192, false);
    CHECK(!part.ordered && part.cut == 4096);
    // Two batches are produced, but without split_prefill/dual_prefill there is
    // no ping-pong overlap. This option is not the one-pass-4096 solution.
    CHECK(!split_prefill(e, 8192));
}

static void test_rows_1_to_65_thresholds() {
    for (unsigned m = 1; m <= 65; ++m) {
        Engine e;
        e.pingpong = true;
        e.pingpong_min = 4097;
        // Cold known-length prompt: canonical 4096 slice, live rows m.
        set_prompt_plan(e, 4096, 0, m);
        Run run{0, 0, m, 0, 0};
        CHECK(!split_prefill(e, m));
        const auto part = prompt_partition(e.plan, {&run, 1}, m, false);
        CHECK(!part.ordered && part.cut == m);
        const auto cold = prompt_shape(e, 0, m, {m, 0});
        CHECK(cold.original == 4096 && cold.offset == 0);
        const unsigned bf16_launch = cold.launch(m, false);
        const unsigned fp8_launch = cold.launch(m, true);
        CHECK(bf16_launch == (m <= 16 ? 17u : m));
        CHECK(fp8_launch == (m <= 64 ? 65u : m));
        // Restored-prefix tail keeps pre17 step-local shape in this new base.
        set_prompt_plan(e, 256 + m, 256, m, 0, 256);
        const auto restored = prompt_shape(e, 0, m, {m, 0});
        CHECK(restored.original == m && restored.offset == 0);
        CHECK(restored.launch(m, false) == m);
        CHECK(restored.launch(m, true) == m);
        CHECK((restored.original >= e.grouped_min) == (m >= 65));
        const auto tile = restored.tile(0, kEngramChunkRows);
        CHECK(tile.original == m && tile.offset == 0);
        CHECK(tile.launch(m, true) == m);
    }
}

static void test_offsets_staging_and_restored_prefix() {
    Engine e;
    e.pingpong = true;
    e.pingpong_min = 4097;
    // 4096 rows starting at an unaligned offset: canonical physical cut at 4096.
    set_prompt_plan(e, 8192, 100, 4096);
    Run run{0, 0, 4096, 100, 0};
    CHECK(!split_prefill(e, 4096));
    const auto offset_part = prompt_partition(e.plan, {&run, 1}, 4096, false);
    CHECK(!offset_part.ordered && offset_part.cut == 3996);
    CHECK(4096 - offset_part.cut == 100);
    const auto first = prompt_shape(e, 0, 3996, {3996, 0});
    const auto second = prompt_shape(e, 3996, 100, {100, 0});
    CHECK(first.original == 4096 && first.offset == 100);
    CHECK(second.original == 4096 && second.offset == 0);
    // Restored prefix at a 4096 boundary: one aligned 4096 pass, local shape.
    set_prompt_plan(e, 8192, 4096, 4096, 0, 4096);
    Run boundary{0, 0, 4096, 4096, 0};
    CHECK(!split_prefill(e, 4096));
    const auto boundary_part = prompt_partition(e.plan, {&boundary, 1}, 4096, false);
    CHECK(!boundary_part.ordered && boundary_part.cut == 4096);
    const auto boundary_source = prompt_shape(e, 0, 4096, {4096, 0});
    CHECK(boundary_source.original == 4096 && boundary_source.offset == 0);
    // Restored unaligned 8192 ring: parent's absolute cuts remain unchanged
    // under the opt-in threshold (three canonical segments).
    set_prompt_plan(e, 256 + 8192, 256, 8192, 0, 256);
    Run restored{0, 0, 8192, 256, 0};
    CHECK(split_prefill(e, 8192));
    const auto restored_part = prompt_partition(e.plan, {&restored, 1}, 8192, true);
    CHECK(restored_part.ordered && restored_part.cut == 3840);
    CHECK(prompt_tile_end(e.plan, 0) == 3840);
    CHECK(prompt_tile_end(e.plan, 3840) == 7936);
    CHECK(prompt_tile_end(e.plan, 7936) == 8192);
    // Restored prefix at unaligned start, 4096 rows: canonical cut, no overlap.
    set_prompt_plan(e, 256 + 4096, 256, 4096, 0, 256);
    Run restored4096{0, 0, 4096, 256, 0};
    CHECK(!split_prefill(e, 4096));
    const auto restored4096_part = prompt_partition(e.plan, {&restored4096, 1}, 4096, false);
    CHECK(!restored4096_part.ordered && restored4096_part.cut == 3840);
}

int main() {
    test_4096_single_with_configuration();
    test_default_still_splits_4096();
    test_8192_keeps_two_lane_overlap();
    test_always_single_option_rejected_for_overlap();
    test_rows_1_to_65_thresholds();
    test_offsets_staging_and_restored_prefix();
    std::printf("p7_schedule_4096: %u checks, %u failures\n", checks, failures);
    return failures ? 1 : 0;
}
