// Standalone CPU regression for P7 prefix-hit tail projection shapes.
//
// The failing precision traces are (257,258)-token prompts restored from a
// 256-token prefix with 1-2 row tails. P7's absolute prompt slice must not
// change those steps from pre17's step-local projection class.
#include "runtime_internal.hpp"
#include <cstdio>
#include <cstdlib>

using namespace hmrt;

namespace hmrt {
// The production destructors live in objects not needed by this pure helper
// test. Provide link stubs without touching the runtime library.
struct CpProgram::MemoryOps {};
CpProgram::~CpProgram() {}
void EngramPrefetch::stop() {}
}

static unsigned checks = 0, failures = 0;
#define CHECK(x) do { \
    ++checks; \
    if (!(x)) { \
        ++failures; \
        std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); \
    } \
} while (0)

static void test_prefix_hit_tail_257() {
    Engine e;
    e.plan.slots.resize(1);
    auto &slot = e.plan.slots[0];
    slot.kind = 1;
    slot.pos = 256;
    slot.total_prompt_tokens = 257;
    slot.prefix.scope = 7;
    slot.prefix.target = 256;
    slot.prefix.id = 0; // matched prefix: restored tail step
    e.plan.rows.resize(1);
    e.plan.rows[0].slot_index = 0;
    e.plan.rows[0].abs_pos = 256;

    // Old absolute behavior: {original=257, offset=256}, which launches
    // padded BF16(17)/FP8(65) and selects hc_proj prefill + grouped MoE.
    const ProjectionSlice old{257, 256};
    CHECK(old.original > 16 && old.original >= 65);
    CHECK(old.launch(1, false) == 17 && old.launch(1, true) == 65);

    const auto ps = prompt_slice(slot, 256);
    CHECK(ps.original == 1 && ps.offset == 0);
    const auto pp = prompt_projection(e, 0);
    CHECK(pp.original == 1 && pp.offset == 0);
    const auto source = prompt_shape(e, 0, 1, {1, 0});
    CHECK(source.original == 1 && source.offset == 0);
    CHECK(source.launch(1, false) == 1 && source.launch(1, true) == 1);
    CHECK(source.original <= 16 && source.original < 65);
    const auto engram = source.tile(0, kEngramChunkRows);
    CHECK(engram.original == 1 && engram.offset == 0);
    CHECK(engram.launch(1, true) == 1);

    Run run{0, 0, 1, 256, 0};
    const auto part = prompt_partition(e.plan, {&run, 1}, 1, false);
    CHECK(!part.ordered && part.cut == 1);
}

static void test_prefix_hit_tail_258() {
    Engine e;
    e.plan.slots.resize(1);
    auto &slot = e.plan.slots[0];
    slot.kind = 1;
    slot.pos = 256;
    slot.total_prompt_tokens = 258;
    slot.prefix.scope = 7;
    slot.prefix.target = 256;
    slot.prefix.id = 0;
    e.plan.rows.resize(2);
    for (unsigned i = 0; i < 2; ++i) {
        e.plan.rows[i].slot_index = 0;
        e.plan.rows[i].abs_pos = 256 + i;
    }

    const ProjectionSlice old{258, 256};
    CHECK(old.launch(2, false) == 17 && old.launch(2, true) == 65);
    const auto ps0 = prompt_slice(slot, 256);
    const auto ps1 = prompt_slice(slot, 257);
    CHECK(ps0.original == 2 && ps0.offset == 0);
    CHECK(ps1.original == 2 && ps1.offset == 1);
    const auto pp0 = prompt_projection(e, 0);
    const auto pp1 = prompt_projection(e, 1);
    CHECK(pp0.original == 2 && pp0.offset == 0);
    CHECK(pp1.original == 2 && pp1.offset == 1);
    const auto source = prompt_shape(e, 0, 2, {2, 0});
    CHECK(source.original == 2 && source.offset == 0);
    CHECK(source.launch(2, false) == 2 && source.launch(2, true) == 2);
    CHECK(source.original <= 16 && source.original < 65);
    const auto engram = source.tile(0, kEngramChunkRows);
    CHECK(engram.original == 2 && engram.offset == 0);
    CHECK(engram.launch(2, true) == 2);

    Run run{0, 0, 2, 256, 0};
    const auto part = prompt_partition(e.plan, {&run, 1}, 2, false);
    CHECK(!part.ordered && part.cut == 2);
}

static void test_cold_absolute_shape_retained() {
    Engine e;
    e.plan.slots.resize(1);
    auto &slot = e.plan.slots[0];
    slot.kind = 1;
    slot.pos = 0;
    slot.total_prompt_tokens = 257;
    // No matched prefix: id stays kNoPrefix. Cold known-length slicing is
    // unchanged by the prefix-tail guard.
    CHECK(slot.prefix.id == kNoPrefix);
    e.plan.rows.resize(257);
    for (unsigned i = 0; i < e.plan.rows.size(); ++i) {
        e.plan.rows[i].slot_index = 0;
        e.plan.rows[i].abs_pos = i;
    }
    const auto slice = prompt_slice(slot, 256);
    CHECK(slice.original == 257 && slice.offset == 256);
    CHECK(prompt_projection(e, 256).original == 257);
    const auto shape = prompt_shape(e, 256, 1, {1, 0});
    CHECK(shape.original == 257 && shape.offset == 256);
    CHECK(shape.launch(1, false) == 17);
    CHECK(shape.launch(1, true) == 65);

    // A 4096-boundary prefix hit has the same tail shape either way; it must
    // still not be normalized through a stale in-block offset.
    slot.pos = 4096;
    slot.total_prompt_tokens = 4097;
    slot.prefix.target = 4096;
    slot.prefix.id = 0;
    e.plan.rows.resize(1);
    e.plan.rows[0].slot_index = 0;
    e.plan.rows[0].abs_pos = 4096;
    const auto bps = prompt_slice(slot, 4096);
    CHECK(bps.original == 1 && bps.offset == 0);
    const auto boundary = prompt_shape(e, 0, 1, {1, 0});
    CHECK(boundary.original == 1 && boundary.offset == 0);
    const auto bpp = prompt_projection(e, 0);
    CHECK(bpp.original == 1 && bpp.offset == 0);
}

static void test_pipe_fallback_matches_pre17() {
    Engine e;
    PipeState pipe;
    e.pipe = &pipe;
    e.plan.slots.resize(1);
    auto &slot = e.plan.slots[0];
    slot.kind = 1;
    slot.pos = 256;
    slot.total_prompt_tokens = 257;
    slot.prefix.target = 256;
    slot.prefix.id = 0;
    e.plan.rows.resize(1);
    e.plan.rows[0].slot_index = 0;
    e.plan.rows[0].abs_pos = 256;

    // target_stage and Engram use the trimmed step-local slice; index-key
    // projection stays on the same trimmed {1, 0} slice without pipe padding.
    const auto source = prompt_shape(e, 0, 1, {1, 0});
    CHECK(source.original == 1 && source.offset == 0);
    const auto pp = prompt_projection(e, 0);
    CHECK(pp.original == 1 && pp.offset == 0);
}

static void test_multistep_resumed_prefix_start() {
    // Step 2+ inside the first resumed 4096 block clears slot.prefix.id,
    // so prefix_start must preserve exact tile() and launch() parity.
    SlotMeta step1{};
    step1.kind = 1;
    step1.pos = 128;
    step1.prefix.id = 0;
    step1.prefix_start = 128;
    step1.total_prompt_tokens = 4096;

    SlotMeta step2 = step1;
    step2.pos = 640;
    step2.prefix.id = kNoPrefix;

    const auto single_at_640 = prompt_slice(step1, 640);
    const auto step2_at_640 = prompt_slice(step2, 640);
    CHECK(single_at_640.original == 3968 && single_at_640.offset == 512);
    CHECK(step2_at_640.original == single_at_640.original &&
          step2_at_640.offset == single_at_640.offset);
    CHECK(step2_at_640.tile(0, 256).offset == single_at_640.tile(0, 256).offset);

    SlotMeta small1{};
    small1.kind = 1;
    small1.pos = 128;
    small1.prefix.id = 0;
    small1.prefix_start = 128;
    small1.total_prompt_tokens = 144;
    SlotMeta small2 = small1;
    small2.pos = 136;
    small2.prefix.id = kNoPrefix;
    const auto s1 = prompt_slice(small1, 136);
    const auto s2 = prompt_slice(small2, 136);
    CHECK(s2.original == 16 && s2.offset == 8);
    CHECK(s2.launch(8, false) == s1.launch(8, false));
    CHECK(s2.launch(8, true) == s1.launch(8, true));
}

static void test_restored_prompt_partitions() {
    // The absolute 4096 cuts still apply to an unaligned ring. Arithmetic
    // inside a restored step uses the resumed rows, never the cached prefix.
    Engine e;
    auto &plan = e.plan;
    plan.slots.resize(1);
    auto &slot = plan.slots.front();
    slot.kind = 1;
    slot.prefix.scope = 7;
    slot.prefix.id = 0;
    for (unsigned start = 256; start < 4096; start += 256) {
        slot.pos = slot.prefix.target = start;
        slot.total_prompt_tokens = start + 8192;
        plan.rows.resize(8192);
        for (unsigned i = 0; i < 8192; ++i) {
            plan.rows[i].slot_index = 0;
            plan.rows[i].abs_pos = start+i;
        }
        Run run{0,0,8192,start,0};
        const auto part = prompt_partition(plan,{&run,1},8192,true);
        CHECK(part.ordered && part.cut == 4096-start);
        const auto first = prompt_tile_end(plan,0);
        CHECK(first == 4096-start);
        CHECK(prompt_tile_end(plan,4096-start) == 8192-start);
        CHECK(prompt_tile_end(plan,8192-start) == 8192);
    }
}


int main() {
    test_restored_prompt_partitions();
    test_prefix_hit_tail_257();
    test_prefix_hit_tail_258();
    test_cold_absolute_shape_retained();
    test_pipe_fallback_matches_pre17();
    test_multistep_resumed_prefix_start();
    std::printf("p7_prefix_tail: %u checks, %u failures\n", checks, failures);
    return failures ? 1 : 0;
}
