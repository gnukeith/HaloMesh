// CPU-only checks for the default-off HM_PREFILL_FOCUS_SINGLE_4096 compile arm.
//
// Compile twice:
//   -O2 ... -DHM_PREFILL_FOCUS_SINGLE_4096=0
//   -O2 ... -DHM_PREFILL_FOCUS_SINGLE_4096=1
//
// The option only changes split_prefill(): an eligible exact 4096-row prompt
// step stays single-lane; every other eligible step keeps its original result.
#include "runtime_internal.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>

namespace hmrt {
struct CpProgram::MemoryOps {};
CpProgram::~CpProgram() {}
void EngramPrefetch::stop() {}
} // namespace hmrt

// Exact frozen softmax/MoE scratch formulas from p7tail17's linear.hip and
// grouped.hpp, so workspace_layout can be linked without HIP or a device.
static size_t ref_schedule_bytes(unsigned m) { return m <= 16 ? 9296 : 135440; }
static size_t ref_tile_capacity(unsigned m, unsigned experts) {
    if (6u * m <= 16u * experts) {
        const unsigned active = std::min(6u * m, experts);
        return active + (6u * m - active) / 16u;
    }
    const unsigned dense = experts + (6u * m + 31u) / 32u;
    return std::max(2u * experts, dense);
}
extern "C" size_t hm_moe_grouped_scratch_bytes(unsigned m, unsigned k, unsigned h,
                                               unsigned experts) {
    if (!m || m > 4096 || !k || k % 32 || k > 65536 || !h || h % 32 || h > 65536 ||
        !experts || experts > 512)
        return 0;
    return size_t(m) * (2u * (size_t(6) * k + size_t(7) * h) +
                        4u * (size_t(7) * (h / 32) + size_t(7))) +
           sizeof(unsigned) + size_t(ref_tile_capacity(m, experts)) * 12u;
}
extern "C" size_t hm_moe_decode_dedup_scratch_bytes(unsigned m, unsigned k, unsigned h,
                                                    unsigned experts, unsigned topk) {
    if (!m || m > 64 || !topk || topk > 8 || experts < topk || experts > 512 ||
        !k || k % 32 || k > 65536 || !h || h % 32 || h > 65536)
        return 0;
    const size_t jobs = size_t(m) * (topk + 1);
    return ref_schedule_bytes(m) + jobs * k * sizeof(uint16_t) +
           (jobs * h + size_t(m) * k) / 32 * 68;
}

using namespace hmrt;

static unsigned checks = 0, failures = 0;
#define CHECK(x) do { \
    ++checks; \
    if (!(x)) { \
        ++failures; \
        std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); \
    } \
} while (0)

static constexpr bool kFocus = HM_PREFILL_FOCUS_SINGLE_4096 != 0;
static_assert(2 * kWindow == 256);
static_assert(kAttnBatchRows == 4096);
static_assert(kMaxRows == 8192);

static void make_eligible_engine(Engine &e) {
    e.pingpong = true;
    e.pingpong_min = 256;
    e.plan = StepPlan{};
    e.plan.slots.resize(1);
    e.plan.slots[0].kind = 1;
    e.plan.rows.resize(kMaxRows);
    for (auto &r : e.plan.rows) r.kind = 0;
}

static bool expected_split(const Engine &e, unsigned rows) {
    if (!e.pingpong || rows < 2 * kWindow || rows < e.pingpong_min) return false;
    if (e.plan.slots.size() != 1 || e.plan.slots[0].kind != 1 ||
        e.plan.n_image_rows || e.plan.spec_verify)
        return false;
    if (!std::all_of(e.plan.rows.begin(), e.plan.rows.end(),
                     [](const RowPlan &r) { return r.kind == 0; }))
        return false;
    return !(kFocus && rows == kAttnBatchRows);
}

static void test_exhaustive_split_predicate_1_to_8192() {
    Engine e;
    make_eligible_engine(e);
    for (unsigned rows = 1; rows <= kMaxRows; ++rows) {
        CHECK(split_prefill(e, rows) == expected_split(e, rows));
    }
    // Default/focus edge points.
    CHECK(!split_prefill(e, 255));
    CHECK(split_prefill(e, 256));
    CHECK(split_prefill(e, 4095));
    CHECK(split_prefill(e, 4096) == !kFocus);
    CHECK(split_prefill(e, 4097));
    CHECK(split_prefill(e, 8192));

    // The option must not alter any other admission arm.
    e.pingpong = false;
    for (unsigned rows = 1; rows <= kMaxRows; ++rows)
        CHECK(!split_prefill(e, rows));
    make_eligible_engine(e);
    e.plan.n_image_rows = 1;
    for (unsigned rows : {256u, 4096u, 8192u}) CHECK(!split_prefill(e, rows));
    make_eligible_engine(e);
    e.plan.spec_verify = 1;
    for (unsigned rows : {256u, 4096u, 8192u}) CHECK(!split_prefill(e, rows));
    make_eligible_engine(e);
    e.plan.slots[0].kind = 0;
    for (unsigned rows : {256u, 4096u, 8192u}) CHECK(!split_prefill(e, rows));
    make_eligible_engine(e);
    e.plan.rows[0].kind = 1;
    for (unsigned rows : {256u, 4096u, 8192u}) CHECK(!split_prefill(e, rows));
    make_eligible_engine(e);
    e.plan.slots.resize(2);
    e.plan.slots[1].kind = 1;
    for (unsigned rows : {256u, 4096u, 8192u}) CHECK(!split_prefill(e, rows));

    // Explicit pingpong_min overrides remain governed only by that threshold.
    make_eligible_engine(e);
    e.pingpong_min = 4096;
    for (unsigned rows = 1; rows <= kMaxRows; ++rows) {
        const bool want = rows >= 4096 && !(kFocus && rows == 4096);
        CHECK(split_prefill(e, rows) == want);
    }
    e.pingpong_min = 4097;
    for (unsigned rows = 1; rows <= kMaxRows; ++rows)
        CHECK(split_prefill(e, rows) == (rows >= 4097));
}

static void test_reduction_thresholds_and_prefix_257_258() {
    Engine e;
    make_eligible_engine(e);
    // Exact reduction classes for every live row count 1..65 on the canonical
    // 4096 slice must not depend on the scheduling option.
    e.plan.slots[0].total_prompt_tokens = 4096;
    for (unsigned rows = 1; rows <= 65; ++rows) {
        const auto shape = prompt_shape(e, 0, rows, {rows, 0});
        CHECK(shape.original == 4096 && shape.offset == 0);
        CHECK(shape.launch(rows, false) == (rows <= 16 ? 17u : rows));
        CHECK(shape.launch(rows, true) == (rows <= 64 ? 65u : rows));
    }

    // 256-token prefix hit with one/two-row tails: both rows 1 and 2 stay
    // single-lane in both arms and keep the pre17 step-local projection shape.
    for (unsigned total : {257u, 258u}) {
        make_eligible_engine(e);
        e.plan.rows.resize(total - 256);
        auto &slot = e.plan.slots[0];
        slot.pos = 256;
        slot.total_prompt_tokens = total;
        slot.prefix.id = 0;
        slot.prefix.target = 256;
        for (unsigned i = 0; i < total - 256; ++i)
            e.plan.rows[i].abs_pos = 256 + i;
        Run run{0, 0, total - 256, 256, 0};
        CHECK(!split_prefill(e, total - 256));
        const auto part = prompt_partition(e.plan, {&run, 1}, total - 256, false);
        CHECK(!part.ordered && part.cut == total - 256);
        const auto shape = prompt_shape(e, 0, total - 256, {total - 256, 0});
        CHECK(shape.original == total - 256 && shape.offset == 0);
        CHECK(shape.launch(total - 256, false) == total - 256);
        CHECK(shape.launch(total - 256, true) == total - 256);
        CHECK(shape.original < 65);
    }
}

static void test_absolute_69650_cuts() {
    Engine e;
    // Unaligned 8192-row ring ending at declared length 69650. Both arms keep
    // 8192 dual and the two absolute cuts at 65536 and 69632.
    make_eligible_engine(e);
    e.plan.rows.resize(8192);
    auto &slot = e.plan.slots[0];
    slot.pos = 61458;
    slot.total_prompt_tokens = 69650;
    for (unsigned i = 0; i < 8192; ++i) e.plan.rows[i].abs_pos = 61458 + i;
    Run ring{0, 0, 8192, 61458, 0};
    CHECK(split_prefill(e, 8192));
    const auto ring_part = prompt_partition(e.plan, {&ring, 1}, 8192, true);
    CHECK(ring_part.ordered && ring_part.cut == 4078);
    CHECK(prompt_tile_end(e.plan, 0) == 4078);
    CHECK(prompt_tile_end(e.plan, 4078) == 8174);
    CHECK(prompt_tile_end(e.plan, 8174) == 8192);

    // An exact 4096-row aligned slice at 65536 remains one canonical block.
    // Default splits 2x2048; focus arm leaves it unsplit.
    make_eligible_engine(e);
    e.plan.rows.resize(4096);
    e.plan.slots[0].pos = 65536;
    e.plan.slots[0].total_prompt_tokens = 69650;
    for (unsigned i = 0; i < 4096; ++i) e.plan.rows[i].abs_pos = 65536 + i;
    Run aligned{0, 0, 4096, 65536, 0};
    const bool dual = split_prefill(e, 4096);
    CHECK(dual == !kFocus);
    const auto aligned_part = prompt_partition(e.plan, {&aligned, 1}, 4096, dual);
    CHECK(!aligned_part.ordered);
    CHECK(aligned_part.cut == (kFocus ? 4096u : 2048u));

    // A 4096-row step crossing the 65536 cut still uses the absolute cut in
    // both arms; only the focus arm runs the two resulting batches serially.
    make_eligible_engine(e);
    e.plan.rows.resize(4096);
    e.plan.slots[0].pos = 61458;
    e.plan.slots[0].total_prompt_tokens = 69650;
    for (unsigned i = 0; i < 4096; ++i) e.plan.rows[i].abs_pos = 61458 + i;
    Run crossing{0, 0, 4096, 61458, 0};
    const bool crossing_dual = split_prefill(e, 4096);
    CHECK(crossing_dual == !kFocus);
    const auto crossing_part = prompt_partition(e.plan, {&crossing, 1}, 4096, crossing_dual);
    CHECK(!crossing_part.ordered && crossing_part.cut == 4078);
}

static void setup_workspace_weights(Engine &e, bool dfly, bool dual) {
    e.cfg.kv_pool_bytes = size_t(2048) * HM_KV_PAGE_BYTES;
    e.pingpong = dual;
    e.w.layers.resize(dfly ? kLayers : kLayers + kMtpLayers);
    for (unsigned i = 0; i < e.w.layers.size(); ++i) {
        auto &l = e.w.layers[i];
        l.experts_count = i < kLayers ? kExperts : kMtpExperts;
        l.experts.resize(l.experts_count + 1);
        l.experts_u2.resize(l.experts_count);
    }
    if (dfly) {
        e.w.dfly = std::make_unique<ModelWeights::DflyW>();
        for (auto &l : e.w.dfly->layers) l.experts.resize(kMtpExperts);
    }
}

static void test_tight_memory_unsplit_4096() {
    // Compile option changes no workspace fields or allocation. With pingpong
    // enabled, unsplit 4096 still uses the full existing dual-lane budget;
    // there are no extra allocations and no memory reclaimed by the test arm.
    for (bool dfly : {false, true}) {
        for (bool dual : {false, true}) {
            Engine e;
            setup_workspace_weights(e, dfly, dual);
            const auto bytes = workspace_layout(e);
            CHECK(bytes.grouped == 298579712u);
            if (!dfly && !dual) CHECK(bytes.arena == 4180359424u);
            if (!dfly && dual) CHECK(bytes.arena == 4754546688u);
            if (dfly && !dual) CHECK(bytes.arena == 4232132864u);
            if (dfly && dual) CHECK(bytes.arena == 4806320128u);
            CHECK(bytes.private_lane == (dual ? 275607552u : 0u));
            // The predicate sees the same workspace engine: exact 4096 is
            // single-lane only in the focus arm, while 8192 stays dual both.
            e.plan = StepPlan{};
            e.plan.slots.resize(1);
            e.plan.slots[0].kind = 1;
            e.plan.rows.resize(8192);
            for (auto &r : e.plan.rows) r.kind = 0;
            CHECK(split_prefill(e, 4096) == (!kFocus && dual));
            CHECK(split_prefill(e, 8192) == dual);
        }
    }
}

int main() {
    test_exhaustive_split_predicate_1_to_8192();
    test_reduction_thresholds_and_prefix_257_258();
    test_absolute_69650_cuts();
    test_tight_memory_unsplit_4096();
    std::printf("p7_focus_4096 (arm=%s): %u checks, %u failures\n",
                kFocus ? "focus=1" : "focus=0", checks, failures);
    return failures ? 1 : 0;
}
