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

    CHECK(!prompt_slice(slot, 256).original);
    CHECK(prompt_projection(e, 0).original == 0);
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
    CHECK(!prompt_slice(slot, 256).original);
    CHECK(!prompt_slice(slot, 257).original);
    CHECK(prompt_projection(e, 0).original == 0);
    CHECK(prompt_projection(e, 1).original == 0);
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
    CHECK(!prompt_slice(slot, 4096).original);
    const auto boundary = prompt_shape(e, 0, 1, {1, 0});
    CHECK(boundary.original == 1 && boundary.offset == 0);
    CHECK(prompt_projection(e, 0).original == 0);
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

    // target_stage and Engram retain pre17's pipe fallback; the index-key
    // projection must not pick that fallback up (pre17 passed original=0).
    const auto source = prompt_shape(e, 0, 1, {1, 0});
    CHECK(source.original == 1 && source.offset == 0);
    CHECK(prompt_projection(e, 0).original == 0);
}

int main() {
    test_prefix_hit_tail_257();
    test_prefix_hit_tail_258();
    test_cold_absolute_shape_retained();
    test_pipe_fallback_matches_pre17();
    std::printf("p7_prefix_tail: %u checks, %u failures\n", checks, failures);
    return failures ? 1 : 0;
}
