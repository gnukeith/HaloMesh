#include "crop_plan.hpp"
#include "test_common.hpp"
#include "halomesh_ocr.h"
#include "kernels.hpp"
#include "vision.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace hm::ocr;

constexpr uint64_t kMiB = 1024ull * 1024ull;

std::vector<CpuRankDescriptor> make_3node_ranks(bool admit_remotes = true,
                                                uint64_t extra_headroom_mib = 1024ull,
                                                uint64_t dyn_cap_mib = 512ull) {
    // Representative 3-node CPU cluster with >3 GiB headroom after static OCR reservation.
    const uint64_t static_res = 2350ull * kMiB; // active weights + fixed scratch
    const uint64_t avail = static_res + kCropPlanMinHeadroomBytes + extra_headroom_mib * kMiB;
    std::vector<CpuRankDescriptor> ranks;
    for (uint32_t r = 0; r < 3u; ++r) {
        CpuRankDescriptor d{};
        d.rank_id = r;
        d.available = true;
        d.explicitly_admitted = (r == 0u) ? true : admit_remotes;
        d.max_concurrent_crops = 8u;
        d.available_mem_bytes = avail;
        d.reserved_static_bytes = static_res;
        d.max_kv_and_scratch_bytes = dyn_cap_mib * kMiB;
        ranks.push_back(d);
    }
    return ranks;
}

std::vector<CropSpec> make_uniform_profile(uint32_t count, uint32_t visual_tokens,
                                           uint32_t max_new_tokens,
                                           hm_ocr_task_t task = HM_OCR_TASK_OCR) {
    std::vector<CropSpec> specs(count);
    for (uint32_t i = 0; i < count; ++i) {
        specs[i].reading_order = i;
        specs[i].task = task;
        specs[i].visual_tokens = visual_tokens;
        specs[i].max_new_tokens = max_new_tokens;
    }
    return specs;
}

std::vector<CropOutcome> simulate_outcomes(const CropPlan &plan, bool reverse_completion) {
    std::vector<CropOutcome> out;
    out.reserve(plan.crops.size());
    for (const auto &pc : plan.crops) {
        CropOutcome o{};
        o.owner_id = plan.owner_id;
        o.canonical_index = pc.canonical_index;
        o.reading_order = pc.reading_order;
        o.rank_id = pc.rank_id;
        o.status = HM_OCR_OK;
        o.visual_tokens = pc.visual_tokens;
        o.generated_tokens = std::min(pc.max_new_tokens, 32u);
        o.payload_tag = 1000ull + pc.reading_order;
        out.push_back(o);
    }
    if (reverse_completion) std::reverse(out.begin(), out.end());
    return out;
}

void test_d1_roofline_mac_and_kv_parity() {
    const CropModelShape shape{};
    HM_CHECK(kv_bytes_per_token(shape) == 18432ull);
    HM_CHECK(prompt_text_tokens_for_task(HM_OCR_TASK_OCR) == 13u);
    HM_CHECK(prompt_text_tokens_for_task(HM_OCR_TASK_TABLE) == 13u);
    HM_CHECK(prompt_text_tokens_for_task(HM_OCR_TASK_SEAL) == 14u);

    // Exact reference MACs from D1_ocr_roofline.py vl_macs_per_region(..., full_logits=False).
    struct RefCase {
        uint32_t m;
        uint32_t text;
        uint32_t out;
        uint64_t expected_macs;
    };
    const RefCase cases[] = {
        {144u, 13u, 48u, 320148160512ull},   // W1
        {192u, 13u, 80u, 441717538816ull},   // W2
        {256u, 13u, 128u, 613757206528ull},  // W3
        {1280u, 13u, 512u, 4406040838144ull}, // W4
        {144u, 14u, 48u, 320418078720ull},   // SEAL
    };
    for (const auto &c : cases) {
        uint64_t macs = 0u;
        std::string err;
        HM_CHECK(estimate_crop_macs(shape, c.m, c.text, c.out, macs, err) == HM_OCR_OK);
        HM_CHECK(macs == c.expected_macs);
    }
    std::printf("[PASS] test_d1_roofline_mac_and_kv_parity\n");
}

void test_w1_to_w4_3node_plans() {
    const CropModelShape shape{};
    const auto ranks = make_3node_ranks(true);
    CropPlanPolicy policy{};
    policy.coordinator_rank_id = 0u;
    policy.allow_remote_ranks = true;
    policy.max_batch_crops = 8u;

    struct WProfile {
        const char *name;
        uint32_t crops;
        uint32_t m;
        uint32_t g;
        uint32_t exp_counts[3];
        bool exp_remote;
    };
    const WProfile profiles[] = {
        {"W1", 8u, 144u, 48u, {3u, 3u, 2u}, true},
        {"W2", 15u, 192u, 80u, {5u, 5u, 5u}, true},
        {"W3", 24u, 256u, 128u, {8u, 8u, 8u}, true},
        {"W4", 1u, 1280u, 512u, {1u, 0u, 0u}, false},
    };

    for (const auto &p : profiles) {
        const auto specs = make_uniform_profile(p.crops, p.m, p.g);
        CropPlan plan{};
        std::string err;
        HM_CHECK(build_crop_plan(42u, specs, ranks, policy, shape, nullptr, plan, err) ==
                 HM_OCR_OK);
        HM_CHECK(plan.owner_id == 42u);
        HM_CHECK(plan.crops.size() == p.crops);
        HM_CHECK(plan.ranks.size() == 3u);
        HM_CHECK(plan.uses_remote_ranks == p.exp_remote);

        uint32_t total_assigned = 0u;
        for (size_t r = 0; r < 3u; ++r) {
            uint32_t rank_crops = 0u;
            for (const auto &b : plan.ranks[r].batches) {
                HM_CHECK(!b.canonical_indices.empty());
                HM_CHECK(b.canonical_indices.size() <= policy.max_batch_crops);
                rank_crops += static_cast<uint32_t>(b.canonical_indices.size());
            }
            HM_CHECK(rank_crops == p.exp_counts[r]);
            HM_CHECK(plan.ranks[r].remaining_mem_bytes > kCropPlanMinHeadroomBytes);
            total_assigned += rank_crops;
        }
        HM_CHECK(total_assigned == p.crops);

        // Verify out-of-order completion reassembles in canonical reading order 0..C-1.
        const auto outcomes = simulate_outcomes(plan, /*reverse_completion=*/true);
        std::vector<CropOutcome> ordered;
        HM_CHECK(assemble_crop_outcomes(plan, outcomes, nullptr, ordered, err) == HM_OCR_OK);
        HM_CHECK(ordered.size() == p.crops);
        for (uint32_t i = 0; i < p.crops; ++i) {
            HM_CHECK(ordered[i].reading_order == i);
            HM_CHECK(ordered[i].payload_tag == 1000ull + i);
        }
    }
    std::printf("[PASS] test_w1_to_w4_3node_plans\n");
}

void test_heterogeneous_page_balances_vs_round_robin_and_is_deterministic() {
    const CropModelShape shape{};
    const auto ranks = make_3node_ranks(true, 1536ull, 1024ull);
    CropPlanPolicy policy{};
    policy.coordinator_rank_id = 0u;
    policy.allow_remote_ranks = true;
    policy.max_batch_crops = 8u;

    // Adversarial heterogeneous page: heavy crops sit at indices 0, 3, 6 so naive mod-3
    // round-robin piles every heavy crop onto rank 0, while small text crops fill the rest.
    std::vector<CropSpec> specs(12);
    for (uint32_t i = 0; i < 12u; ++i) {
        specs[i].reading_order = i;
        if (i == 0u) {
            specs[i].task = HM_OCR_TASK_SPOTTING;
            specs[i].visual_tokens = 1280u;
            specs[i].max_new_tokens = 512u;
        } else if (i == 3u || i == 6u) {
            specs[i].task = HM_OCR_TASK_TABLE;
            specs[i].visual_tokens = 512u;
            specs[i].max_new_tokens = 256u;
        } else if (i == 9u) {
            specs[i].task = HM_OCR_TASK_FORMULA;
            specs[i].visual_tokens = 256u;
            specs[i].max_new_tokens = 128u;
        } else {
            specs[i].task = HM_OCR_TASK_OCR;
            specs[i].visual_tokens = 144u;
            specs[i].max_new_tokens = 48u;
        }
    }

    CropPlan plan{};
    std::string err;
    HM_CHECK(build_crop_plan(77u, specs, ranks, policy, shape, nullptr, plan, err) == HM_OCR_OK);

    // Compare LPT makespan against naive mod-3 round-robin on the exact same crop MACs.
    uint64_t rr_load[3] = {0u, 0u, 0u};
    for (size_t i = 0; i < plan.crops.size(); ++i) {
        rr_load[i % 3u] += plan.crops[i].estimated_macs;
    }
    const uint64_t rr_makespan = std::max({rr_load[0], rr_load[1], rr_load[2]});
    HM_CHECK(plan.makespan_macs < rr_makespan);

    // Every batch must be homogeneous in (task, visual_tokens) and bounded.
    for (const auto &ra : plan.ranks) {
        HM_CHECK(ra.remaining_mem_bytes > kCropPlanMinHeadroomBytes);
        for (const auto &b : ra.batches) {
            HM_CHECK(!b.canonical_indices.empty());
            for (uint32_t idx : b.canonical_indices) {
                HM_CHECK(plan.crops[idx].task == b.task);
                HM_CHECK(plan.crops[idx].visual_tokens == b.visual_tokens);
                HM_CHECK(plan.crops[idx].rank_id == ra.rank_id);
                HM_CHECK(plan.crops[idx].batch_id == b.batch_id);
            }
        }
    }

    // Determinism under input permutation (preserving reading_order).
    std::vector<CropSpec> permuted = specs;
    std::reverse(permuted.begin(), permuted.end());
    CropPlan plan2{};
    HM_CHECK(build_crop_plan(77u, permuted, ranks, policy, shape, nullptr, plan2, err) ==
             HM_OCR_OK);
    HM_CHECK(plan2.makespan_macs == plan.makespan_macs);
    HM_CHECK(plan2.total_macs == plan.total_macs);
    for (const auto &pc2 : plan2.crops) {
        const auto &pc1 = plan.crops[pc2.reading_order];
        HM_CHECK(pc2.rank_id == pc1.rank_id);
        HM_CHECK(pc2.estimated_macs == pc1.estimated_macs);
    }

    // Assembly from permuted plan restores exact canonical reading order 0..11.
    const auto outcomes2 = simulate_outcomes(plan2, /*reverse_completion=*/false);
    std::vector<CropOutcome> ordered2;
    HM_CHECK(assemble_crop_outcomes(plan2, outcomes2, nullptr, ordered2, err) == HM_OCR_OK);
    HM_CHECK(ordered2.size() == 12u);
    for (uint32_t i = 0; i < 12u; ++i) {
        HM_CHECK(ordered2[i].reading_order == i);
        HM_CHECK(ordered2[i].payload_tag == 1000ull + i);
    }
    std::printf("[PASS] test_heterogeneous_page_balances_vs_round_robin_and_is_deterministic\n");
}

void test_rank_admission_remote_gate_and_headroom_floor() {
    const CropModelShape shape{};
    const auto specs = make_uniform_profile(6u, 144u, 48u);
    std::string err;
    CropPlan plan{};

    // 1. No implicit remote activation: explicitly admitted remote rank rejected if policy forbids.
    {
        const auto ranks = make_3node_ranks(/*admit_remotes=*/true);
        CropPlanPolicy local_only{};
        local_only.coordinator_rank_id = 0u;
        local_only.allow_remote_ranks = false;
        HM_CHECK(build_crop_plan(1u, specs, ranks, local_only, shape, nullptr, plan, err) ==
                 HM_OCR_ERR_UNSUPPORTED);
    }

    // 2. Non-admitted remote ranks are ignored when local_only is set; coordinator handles all.
    {
        const auto ranks = make_3node_ranks(/*admit_remotes=*/false);
        CropPlanPolicy local_only{};
        local_only.coordinator_rank_id = 0u;
        local_only.allow_remote_ranks = false;
        HM_CHECK(build_crop_plan(1u, specs, ranks, local_only, shape, nullptr, plan, err) ==
                 HM_OCR_OK);
        HM_CHECK(!plan.uses_remote_ranks);
        HM_CHECK(plan.ranks.size() == 1u);
        HM_CHECK(plan.ranks[0].rank_id == 0u);
    }

    // 3. Fail closed when an explicitly admitted rank is unavailable.
    {
        auto ranks = make_3node_ranks(/*admit_remotes=*/true);
        ranks[2].available = false;
        CropPlanPolicy policy{};
        policy.coordinator_rank_id = 0u;
        policy.allow_remote_ranks = true;
        policy.fail_on_unavailable_rank = true;
        HM_CHECK(build_crop_plan(1u, specs, ranks, policy, shape, nullptr, plan, err) ==
                 HM_OCR_ERR_BUSY);
    }

    // 4. Exact 3 GiB boundary (not strictly > 3 GiB) fails closed with HM_OCR_ERR_OOM.
    {
        auto ranks = make_3node_ranks(/*admit_remotes=*/true);
        ranks[1].available_mem_bytes = ranks[1].reserved_static_bytes + kCropPlanMinHeadroomBytes;
        CropPlanPolicy policy{};
        policy.coordinator_rank_id = 0u;
        policy.allow_remote_ranks = true;
        HM_CHECK(build_crop_plan(1u, specs, ranks, policy, shape, nullptr, plan, err) ==
                 HM_OCR_ERR_OOM);
    }

    // 5. D1_ocr_roofline.py R5 vs R6 headroom parity:
    //    R5 files remaining before dynamic KV: {3.7979, 3.0607, 6.4190} GiB -> admitted.
    //    R6 files remaining before dynamic KV: {3.4679, 2.7307, 6.0890} GiB -> rejected on rank 1.
    {
        auto make_d1_ranks = [](double r0_gib, double r1_gib, double r2_gib) {
            const double gibs[3] = {r0_gib, r1_gib, r2_gib};
            std::vector<CpuRankDescriptor> rs;
            for (uint32_t i = 0; i < 3u; ++i) {
                CpuRankDescriptor d{};
                d.rank_id = i;
                d.available = true;
                d.explicitly_admitted = true;
                d.max_concurrent_crops = 4u;
                d.reserved_static_bytes = 2350ull * kMiB;
                d.available_mem_bytes =
                    d.reserved_static_bytes +
                    static_cast<uint64_t>(gibs[i] * static_cast<double>(kCropPlanGiB));
                d.max_kv_and_scratch_bytes = 256ull * kMiB;
                rs.push_back(d);
            }
            return rs;
        };
        CropPlanPolicy policy{};
        policy.coordinator_rank_id = 0u;
        policy.allow_remote_ranks = true;
        const auto w1_specs = make_uniform_profile(8u, 144u, 48u);
        const auto r5 = make_d1_ranks(3.7979, 3.0607, 6.4190);
        HM_CHECK(build_crop_plan(9u, w1_specs, r5, policy, shape, nullptr, plan, err) == HM_OCR_OK);
        for (const auto &ra : plan.ranks) {
            HM_CHECK(ra.remaining_mem_bytes > kCropPlanMinHeadroomBytes);
        }
        const auto r6 = make_d1_ranks(3.4679, 2.7307, 6.0890);
        HM_CHECK(build_crop_plan(9u, w1_specs, r6, policy, shape, nullptr, plan, err) ==
                 HM_OCR_ERR_OOM);
    }

    // 6. Tight dynamic cap splits a rank's crops into sequential bounded waves.
    {
        const uint64_t one_kv = (144ull + 13ull + 48ull) * kv_bytes_per_token(shape);
        const uint64_t one_sc = estimate_crop_scratch_bytes(shape, 144u, 157u);
        const uint64_t one_dyn = one_kv + one_sc;
        auto ranks = make_3node_ranks(/*admit_remotes=*/false);
        ranks[0].max_kv_and_scratch_bytes = one_dyn + (one_dyn / 2ull); // fits 1 crop, not 2
        CropPlanPolicy local_only{};
        local_only.coordinator_rank_id = 0u;
        local_only.allow_remote_ranks = false;
        local_only.max_batch_crops = 8u;
        HM_CHECK(build_crop_plan(5u, specs, ranks, local_only, shape, nullptr, plan, err) ==
                 HM_OCR_OK);
        HM_CHECK(plan.ranks[0].batches.size() == 6u);
        HM_CHECK(plan.ranks[0].peak_dynamic_bytes == one_dyn);
        HM_CHECK(plan.ranks[0].remaining_mem_bytes > kCropPlanMinHeadroomBytes);
    }
    std::printf("[PASS] test_rank_admission_remote_gate_and_headroom_floor\n");
}

void test_owner_separation_cancellation_and_malformed_outcomes() {
    const CropModelShape shape{};
    const auto ranks = make_3node_ranks(true);
    const auto specs = make_uniform_profile(6u, 144u, 48u);
    CropPlanPolicy policy{};
    policy.coordinator_rank_id = 0u;
    policy.allow_remote_ranks = true;
    std::string err;
    CropPlan plan{};

    // Zero owner_id rejected.
    HM_CHECK(build_crop_plan(0u, specs, ranks, policy, shape, nullptr, plan, err) ==
             HM_OCR_ERR_INVALID);

    // Pre-cancelled plan fails closed.
    std::atomic<bool> cancel{true};
    HM_CHECK(build_crop_plan(11u, specs, ranks, policy, shape, &cancel, plan, err) ==
             HM_OCR_ERR_CANCELLED);
    HM_CHECK(plan.crops.empty());

    // Build valid plan for owner 11.
    cancel.store(false);
    HM_CHECK(build_crop_plan(11u, specs, ranks, policy, shape, &cancel, plan, err) == HM_OCR_OK);

    // Cancelled assembly fails closed.
    const auto good = simulate_outcomes(plan, false);
    std::vector<CropOutcome> out;
    cancel.store(true);
    HM_CHECK(assemble_crop_outcomes(plan, good, &cancel, out, err) == HM_OCR_ERR_CANCELLED);
    HM_CHECK(out.empty());
    cancel.store(false);

    // Cross-owner contamination fails closed.
    {
        auto bad = good;
        bad[2].owner_id = 999u;
        HM_CHECK(assemble_crop_outcomes(plan, bad, &cancel, out, err) == HM_OCR_ERR_INVALID);
        HM_CHECK(out.empty());
    }
    // Missing outcome fails closed.
    {
        auto bad = good;
        bad.pop_back();
        HM_CHECK(assemble_crop_outcomes(plan, bad, &cancel, out, err) == HM_OCR_ERR_MODEL);
        HM_CHECK(out.empty());
    }
    // Duplicate reading_order fails closed.
    {
        auto bad = good;
        bad[1] = bad[0];
        HM_CHECK(assemble_crop_outcomes(plan, bad, &cancel, out, err) == HM_OCR_ERR_MODEL);
        HM_CHECK(out.empty());
    }
    // Spoofed rank_id fails closed.
    {
        auto bad = good;
        bad[0].rank_id = (bad[0].rank_id + 1u) % 3u;
        HM_CHECK(assemble_crop_outcomes(plan, bad, &cancel, out, err) == HM_OCR_ERR_MODEL);
        HM_CHECK(out.empty());
    }
    // Malformed generated_tokens (0 or > max_new_tokens) fails closed.
    {
        auto bad = good;
        bad[0].generated_tokens = 0u;
        HM_CHECK(assemble_crop_outcomes(plan, bad, &cancel, out, err) == HM_OCR_ERR_MODEL);
        bad[0].generated_tokens = 49u;
        HM_CHECK(assemble_crop_outcomes(plan, bad, &cancel, out, err) == HM_OCR_ERR_MODEL);
    }
    // Non-OK worker status propagates and fails closed.
    {
        auto bad = good;
        bad[3].status = HM_OCR_ERR_TIMEOUT;
        HM_CHECK(assemble_crop_outcomes(plan, bad, &cancel, out, err) == HM_OCR_ERR_TIMEOUT);
        HM_CHECK(out.empty());
    }
    std::printf("[PASS] test_owner_separation_cancellation_and_malformed_outcomes\n");
}

void test_build_crop_specs_from_c_inputs() {
    const CropModelShape shape{};
    hm_ocr_crop_input_t inputs[2]{};
    uint8_t dummy[16]{};

    inputs[0].struct_size = sizeof(hm_ocr_crop_input_t);
    inputs[0].task = HM_OCR_TASK_OCR;
    inputs[0].format = HM_OCR_PIXFMT_RGB8;
    inputs[0].data = dummy;
    inputs[0].data_len = sizeof(dummy);
    inputs[0].width = 336u;
    inputs[0].height = 336u;
    inputs[0].max_new_tokens = 64u;

    inputs[1].struct_size = sizeof(hm_ocr_crop_input_t);
    inputs[1].task = HM_OCR_TASK_SPOTTING;
    inputs[1].format = HM_OCR_PIXFMT_ENCODED;
    inputs[1].data = dummy;
    inputs[1].data_len = sizeof(dummy);
    inputs[1].max_new_tokens = 128u;

    std::vector<CropSpec> specs;
    std::string err;
    HM_CHECK(build_crop_specs_from_inputs(inputs, 2u, nullptr, shape, specs, err) == HM_OCR_OK);
    HM_CHECK(specs.size() == 2u);
    HM_CHECK(specs[0].src_width == 336u && specs[0].src_height == 336u);
    HM_CHECK(specs[1].visual_tokens == 2048u); // spotting worst-case max_pixels / 28^2

    const auto ranks = make_3node_ranks(false);
    CropPlanPolicy local_only{};
    local_only.coordinator_rank_id = 0u;
    local_only.allow_remote_ranks = false;
    CropPlan plan{};
    HM_CHECK(build_crop_plan(33u, specs, ranks, local_only, shape, nullptr, plan, err) ==
             HM_OCR_OK);
    HM_CHECK(plan.crops[0].visual_tokens == 144u); // 336x336 -> 12x12 merged tokens
    HM_CHECK(!plan.crops[0].visual_tokens_upper_bound);
    HM_CHECK(plan.crops[1].visual_tokens == 2048u);
    HM_CHECK(plan.crops[1].visual_tokens_upper_bound);

    // Encoded crop actual decoded visual_tokens <= upper bound succeeds; > upper bound fails closed.
    auto outcomes = simulate_outcomes(plan, false);
    outcomes[1].visual_tokens = 256u;
    std::vector<CropOutcome> ordered;
    HM_CHECK(assemble_crop_outcomes(plan, outcomes, nullptr, ordered, err) == HM_OCR_OK);
    outcomes[1].visual_tokens = 2049u;
    HM_CHECK(assemble_crop_outcomes(plan, outcomes, nullptr, ordered, err) == HM_OCR_ERR_MODEL);

    // Invalid aspect ratio >= 200 fails closed via compute_smart_resize.
    specs[0].src_width = 2000u;
    specs[0].src_height = 10u;
    specs[0].visual_tokens = 0u;
    HM_CHECK(build_crop_plan(33u, specs, ranks, local_only, shape, nullptr, plan, err) ==
             HM_OCR_ERR_INVALID);
    std::printf("[PASS] test_build_crop_specs_from_c_inputs\n");
}

void test_encoded_visual_token_bound_is_conservative() {
    const CropModelShape shape{};
    const std::vector<uint32_t> overrides = {0u,      4096u,   16384u, 50000u,  100000u,
                                             112896u, 200000u, 1003520u, 1605632u};
    const std::vector<std::pair<uint32_t, uint32_t>> dims = {
        {1u, 1u},     {2u, 2u},     {5u, 5u},     {10u, 10u}, {28u, 28u},
        {300u, 300u}, {10u, 1000u}, {5u, 950u},   {100u, 10u}, {700u, 50u},
        {600u, 300u}};
    uint32_t checked = 0u;
    for (hm_ocr_task_t task : {HM_OCR_TASK_OCR, HM_OCR_TASK_SPOTTING}) {
        for (uint32_t ov : overrides) {
            uint8_t dummy[4]{};
            hm_ocr_crop_input_t in{};
            in.struct_size = sizeof(in);
            in.task = task;
            in.format = HM_OCR_PIXFMT_ENCODED;
            in.data = dummy;
            in.data_len = sizeof(dummy);
            in.max_new_tokens = 16u;
            in.max_pixels_override = ov;
            std::vector<CropSpec> specs;
            std::string err;
            HM_CHECK(build_crop_specs_from_inputs(&in, 1u, nullptr, shape, specs, err) ==
                     HM_OCR_OK);
            HM_CHECK(specs.size() == 1u && specs[0].visual_tokens_upper_bound);
            const uint32_t max_px =
                ov ? ov
                   : (task == HM_OCR_TASK_SPOTTING ? HM_OCR_SPOTTING_MAX_PIXELS : shape.max_pixels);
            const uint32_t min_px = std::min(shape.min_pixels, max_px);
            for (const auto &d : dims) {
                SmartResizeResult geom{};
                std::string resize_err;
                if (compute_smart_resize(d.second, d.first, shape.patch_size,
                                         shape.spatial_merge_size, min_px, max_px, geom,
                                         resize_err) != HM_OCR_OK) {
                    continue;
                }
                if (geom.num_visual_tokens == 0u ||
                    geom.num_visual_tokens > kCropPlanMaxVisualTokens) {
                    continue;
                }
                HM_CHECK(geom.num_visual_tokens <= specs[0].visual_tokens);
                ++checked;
            }
            // Concrete regression: override 100000 on a 300x300 encoded image resizes to
            // 336x336 -> 144 merged tokens, above the naive floor(100000/784)=127 bound.
            if (ov == 100000u) {
                SmartResizeResult geom{};
                std::string resize_err;
                HM_CHECK(compute_smart_resize(300u, 300u, shape.patch_size,
                                              shape.spatial_merge_size, min_px, max_px, geom,
                                              resize_err) == HM_OCR_OK);
                HM_CHECK(geom.num_visual_tokens == 144u);
                HM_CHECK(specs[0].visual_tokens >= 144u);
                const auto ranks = make_3node_ranks(false);
                CropPlanPolicy policy{};
                policy.coordinator_rank_id = 0u;
                policy.allow_remote_ranks = false;
                CropPlan plan{};
                HM_CHECK(build_crop_plan(19u, specs, ranks, policy, shape, nullptr, plan, err) ==
                         HM_OCR_OK);
                auto outcomes = simulate_outcomes(plan, false);
                outcomes[0].visual_tokens = geom.num_visual_tokens;
                std::vector<CropOutcome> ordered;
                HM_CHECK(assemble_crop_outcomes(plan, outcomes, nullptr, ordered, err) ==
                         HM_OCR_OK);
            }
        }
    }
    HM_CHECK(checked > 50u);
    std::printf("[PASS] test_encoded_visual_token_bound_is_conservative\n");
}

void test_batches_partition_and_respect_bounds() {
    const CropModelShape shape{};
    std::vector<CropSpec> specs;
    struct SpecRow {
        uint32_t ro;
        hm_ocr_task_t task;
        uint32_t vis;
        uint32_t out;
    };
    const SpecRow rows[] = {
        {0u, HM_OCR_TASK_OCR, 1280u, 48u},   {1u, HM_OCR_TASK_OCR, 144u, 16u},
        {2u, HM_OCR_TASK_TABLE, 256u, 32u},  {3u, HM_OCR_TASK_OCR, 1280u, 48u},
        {4u, HM_OCR_TASK_OCR, 144u, 16u},    {5u, HM_OCR_TASK_FORMULA, 512u, 64u},
        {6u, HM_OCR_TASK_OCR, 1280u, 48u},   {7u, HM_OCR_TASK_OCR, 144u, 16u},
        {8u, HM_OCR_TASK_TABLE, 256u, 32u},  {9u, HM_OCR_TASK_OCR, 144u, 16u},
    };
    for (const auto &row : rows) {
        CropSpec s{};
        s.reading_order = row.ro;
        s.task = row.task;
        s.visual_tokens = row.vis;
        s.max_new_tokens = row.out;
        specs.push_back(s);
    }
    auto ranks = make_3node_ranks(true, 2048ull, 1024ull);
    ranks[0].max_concurrent_crops = 3u;
    ranks[1].max_concurrent_crops = 2u;
    ranks[2].max_concurrent_crops = 1u;
    ranks[0].max_kv_and_scratch_bytes = 300ull * kMiB;
    ranks[1].max_kv_and_scratch_bytes = 260ull * kMiB;
    ranks[2].max_kv_and_scratch_bytes = 1024ull * kMiB;
    CropPlanPolicy policy{};
    policy.coordinator_rank_id = 0u;
    policy.allow_remote_ranks = true;
    policy.max_batch_crops = 2u;

    CropPlan plan{};
    std::string err;
    HM_CHECK(build_crop_plan(55u, specs, ranks, policy, shape, nullptr, plan, err) == HM_OCR_OK);
    HM_CHECK(plan.ranks.size() == 3u);
    HM_CHECK(plan.crops.size() == specs.size());
    std::vector<int> seen(specs.size(), 0);
    uint64_t plan_macs = 0u;
    uint64_t plan_makespan = 0u;
    bool any_remote = false;
    for (const auto &ra : plan.ranks) {
        const CpuRankDescriptor *desc = nullptr;
        for (const auto &r : ranks) {
            if (r.rank_id == ra.rank_id) desc = &r;
        }
        HM_CHECK(desc != nullptr);
        const uint64_t slack = desc->available_mem_bytes - desc->reserved_static_bytes -
                               policy.min_headroom_bytes - 1u;
        const uint64_t cap = desc->max_kv_and_scratch_bytes < slack
                                 ? desc->max_kv_and_scratch_bytes
                                 : slack;
        uint64_t rank_macs = 0u;
        uint64_t peak = 0u;
        HM_CHECK(!ra.batches.empty());
        for (const auto &b : ra.batches) {
            HM_CHECK(!b.canonical_indices.empty());
            HM_CHECK(b.canonical_indices.size() <= policy.max_batch_crops);
            HM_CHECK(b.canonical_indices.size() <= desc->max_concurrent_crops);
            uint64_t batch_macs = 0u;
            uint64_t batch_dyn = 0u;
            for (uint32_t idx : b.canonical_indices) {
                HM_CHECK(idx < specs.size());
                seen[idx]++;
                const auto &pc = plan.crops[idx];
                HM_CHECK(pc.rank_id == ra.rank_id && pc.batch_id == b.batch_id);
                HM_CHECK(pc.task == b.task && pc.visual_tokens == b.visual_tokens);
                batch_macs += pc.estimated_macs;
                batch_dyn += pc.kv_bytes + pc.scratch_bytes;
            }
            HM_CHECK(batch_dyn <= cap);
            HM_CHECK(batch_macs == b.total_macs);
            HM_CHECK(batch_dyn <= ra.peak_dynamic_bytes);
            if (batch_dyn > peak) peak = batch_dyn;
            rank_macs += batch_macs;
        }
        HM_CHECK(peak == ra.peak_dynamic_bytes);
        HM_CHECK(rank_macs == ra.total_macs);
        HM_CHECK(ra.remaining_mem_bytes ==
                 desc->available_mem_bytes - desc->reserved_static_bytes - ra.peak_dynamic_bytes);
        HM_CHECK(ra.remaining_mem_bytes > policy.min_headroom_bytes);
        if (ra.rank_id != policy.coordinator_rank_id) any_remote = true;
        plan_macs += rank_macs;
        plan_makespan = std::max(plan_makespan, rank_macs);
    }
    for (int count : seen) HM_CHECK(count == 1);
    HM_CHECK(plan.total_macs == plan_macs && plan.makespan_macs == plan_makespan);
    HM_CHECK(plan.makespan_macs < plan.total_macs);
    HM_CHECK(any_remote && plan.uses_remote_ranks);

    CropPlan plan2{};
    HM_CHECK(build_crop_plan(55u, specs, ranks, policy, shape, nullptr, plan2, err) == HM_OCR_OK);
    HM_CHECK(plan2.total_macs == plan.total_macs && plan2.makespan_macs == plan.makespan_macs);
    for (size_t i = 0; i < plan.crops.size(); ++i) {
        HM_CHECK(plan2.crops[i].rank_id == plan.crops[i].rank_id);
        HM_CHECK(plan2.crops[i].batch_id == plan.crops[i].batch_id);
    }
    std::printf("[PASS] test_batches_partition_and_respect_bounds\n");
}

void test_local_binding_and_exec_order_equivalence() {
    const CropModelShape shape{};
    const uint32_t vis[] = {144u, 1280u, 256u, 512u, 144u, 1280u, 384u};
    const hm_ocr_task_t tasks[] = {HM_OCR_TASK_OCR, HM_OCR_TASK_OCR,     HM_OCR_TASK_TABLE,
                                   HM_OCR_TASK_FORMULA, HM_OCR_TASK_OCR, HM_OCR_TASK_SPOTTING,
                                   HM_OCR_TASK_SEAL};
    std::vector<CropSpec> specs;
    for (uint32_t i = 0; i < 7u; ++i) {
        CropSpec s{};
        s.reading_order = i;
        s.task = tasks[i];
        s.visual_tokens = vis[i];
        s.max_new_tokens = 16u + i;
        specs.push_back(s);
    }
    // Mirror the ocr_api.cpp local-only descriptor for job.slots == 3.
    CpuRankDescriptor local{};
    local.rank_id = 0u;
    local.available = true;
    local.explicitly_admitted = true;
    local.max_concurrent_crops = 3u;
    local.reserved_static_bytes = 2350ull * kMiB;
    local.max_kv_and_scratch_bytes = 2ull * kCropPlanGiB;
    local.available_mem_bytes = local.reserved_static_bytes + kCropPlanMinHeadroomBytes +
                                local.max_kv_and_scratch_bytes + 1ull;
    CropPlanPolicy policy{};
    policy.coordinator_rank_id = 0u;
    policy.allow_remote_ranks = false;
    policy.max_batch_crops = 3u;
    CropPlan plan{};
    std::string err;
    HM_CHECK(build_crop_plan(88u, specs, {local}, policy, shape, nullptr, plan, err) ==
             HM_OCR_OK);
    HM_CHECK(plan.ranks.size() == 1u && plan.ranks[0].rank_id == 0u && !plan.uses_remote_ranks);
    HM_CHECK(plan.ranks[0].remaining_mem_bytes > kCropPlanMinHeadroomBytes);
    HM_CHECK(plan.makespan_macs == plan.total_macs);
    std::vector<uint32_t> order;
    for (const auto &b : plan.ranks[0].batches) {
        HM_CHECK(!b.canonical_indices.empty());
        HM_CHECK(b.canonical_indices.size() <= 3u);
        HM_CHECK(b.canonical_indices.size() <= local.max_concurrent_crops);
        for (uint32_t idx : b.canonical_indices) order.push_back(idx);
    }
    HM_CHECK(order.size() == specs.size());
    {
        std::vector<int> seen(specs.size(), 0);
        for (uint32_t idx : order) {
            HM_CHECK(idx < specs.size());
            seen[idx]++;
        }
        for (int count : seen) HM_CHECK(count == 1);
    }
    auto run_workers = [&](size_t workers) {
        std::vector<int> runs(specs.size(), 0);
        std::vector<uint32_t> tags(specs.size(), 0u);
        std::atomic<size_t> next{0};
        std::mutex mu;
        auto body = [&]() {
            for (;;) {
                const size_t pos = next.fetch_add(1, std::memory_order_relaxed);
                if (pos >= order.size()) break;
                const uint32_t idx = order[pos];
                {
                    std::lock_guard<std::mutex> lock(mu);
                    runs[idx]++;
                    tags[idx] = 1000u + idx;
                }
                if (workers == 3u) std::this_thread::yield();
            }
        };
        std::vector<std::thread> pool;
        pool.reserve(workers - 1u);
        for (size_t t = 1u; t < workers; ++t) pool.emplace_back(body);
        body();
        for (auto &th : pool) th.join();
        for (int count : runs) HM_CHECK(count == 1);
        std::vector<CropOutcome> outcomes(specs.size());
        for (size_t i = 0; i < specs.size(); ++i) {
            const auto &pc = plan.crops[i];
            auto &o = outcomes[i];
            o.owner_id = plan.owner_id;
            o.canonical_index = static_cast<uint32_t>(i);
            o.reading_order = pc.reading_order;
            o.rank_id = pc.rank_id;
            o.status = HM_OCR_OK;
            o.visual_tokens = pc.visual_tokens;
            o.generated_tokens = std::min(pc.max_new_tokens, 8u);
            o.payload_tag = tags[i];
        }
        std::reverse(outcomes.begin(), outcomes.end());
        std::vector<CropOutcome> ordered;
        HM_CHECK(assemble_crop_outcomes(plan, outcomes, nullptr, ordered, err) == HM_OCR_OK);
        std::vector<uint32_t> result;
        for (const auto &o : ordered) result.push_back(o.payload_tag);
        return result;
    };
    const auto serial = run_workers(1u);
    const auto parallel = run_workers(3u);
    HM_CHECK(serial.size() == specs.size() && serial == parallel);
    for (uint32_t i = 0; i < specs.size(); ++i) HM_CHECK(serial[i] == 1000u + i);
    std::printf("[PASS] test_local_binding_and_exec_order_equivalence\n");
}

// ---- Synthetic tiny checkpoint + mock layout provider for integration tests ----
struct ResultSnapshot {
    std::string text;
    std::vector<int32_t> tokens;
    hm_ocr_crop_stats_t stats{};
};

ResultSnapshot snapshot_result(const hm_ocr_result_t *res, size_t index) {
    ResultSnapshot s;
    const char *txt = nullptr;
    size_t len = 0;
    HM_CHECK(hm_ocr_result_text(res, index, &txt, &len) == HM_OCR_OK);
    s.text.assign(txt, len);
    const int32_t *ids = nullptr;
    size_t count = 0;
    HM_CHECK(hm_ocr_result_tokens(res, index, &ids, &count) == HM_OCR_OK);
    if (count) s.tokens.assign(ids, ids + count);
    HM_CHECK(hm_ocr_result_stats(res, index, &s.stats) == HM_OCR_OK);
    s.stats.vision_ms = 0.0;
    s.stats.prefill_ms = 0.0;
    s.stats.decode_ms = 0.0;
    return s;
}

void check_snapshot_equal(const ResultSnapshot &a, const ResultSnapshot &b, bool compare_spec) {
    HM_CHECK(a.text == b.text);
    HM_CHECK(a.tokens == b.tokens);
    HM_CHECK(a.stats.status == b.stats.status);
    HM_CHECK(a.stats.generated_tokens == b.stats.generated_tokens);
    HM_CHECK(a.stats.prompt_tokens == b.stats.prompt_tokens);
    HM_CHECK(a.stats.visual_tokens == b.stats.visual_tokens);
    HM_CHECK(a.stats.resized_width == b.stats.resized_width);
    HM_CHECK(a.stats.resized_height == b.stats.resized_height);
    HM_CHECK(a.stats.grid_h == b.stats.grid_h);
    HM_CHECK(a.stats.grid_w == b.stats.grid_w);
    HM_CHECK(a.stats.hit_eos == b.stats.hit_eos);
    HM_CHECK(a.stats.hit_max_tokens == b.stats.hit_max_tokens);
    HM_CHECK(a.stats.hit_repetition_guard == b.stats.hit_repetition_guard);
    if (compare_spec) {
        HM_CHECK(a.stats.spec_proposed == b.stats.spec_proposed);
        HM_CHECK(a.stats.spec_accepted == b.stats.spec_accepted);
        HM_CHECK(a.stats.spec_verify_steps == b.stats.spec_verify_steps);
    }
}

void write_synth_file(const std::filesystem::path &p, const std::string &s) {
    std::ofstream out(p, std::ios::binary);
    HM_CHECK(out.good());
    out.write(s.data(), static_cast<std::streamsize>(s.size()));
}

std::filesystem::path create_synth_checkpoint() {
    namespace fs = std::filesystem;
    fs::path dir = fs::temp_directory_path() / "hm_ocr_test_crop_plan_synth";
    fs::remove_all(dir);
    fs::create_directories(dir);
    write_synth_file(dir / "config.json", R"({
        "model_type": "paddleocr_vl",
        "torch_dtype": "bfloat16",
        "tie_word_embeddings": false,
        "use_bias": false,
        "use_cache": false,
        "hidden_act": "silu",
        "use_3d_rope": true,
        "rope_is_neox_style": true,
        "hidden_size": 8,
        "intermediate_size": 16,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 8,
        "vocab_size": 32,
        "max_position_embeddings": 1024,
        "rms_norm_eps": 1e-05,
        "rope_theta": 500000,
        "rope_scaling": { "mrope_section": [1, 1, 2], "type": "default" },
        "pad_token_id": 0,
        "image_token_id": 10,
        "vision_start_token_id": 11,
        "vision_end_token_id": 12,
        "video_token_id": 13,
        "vision_config": {
            "torch_dtype": "bfloat16",
            "hidden_act": "gelu_pytorch_tanh",
            "hidden_size": 8,
            "intermediate_size": 16,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_channels": 3,
            "image_size": 4,
            "patch_size": 2,
            "spatial_merge_size": 2,
            "layer_norm_eps": 1e-06
        }
    })");
    write_synth_file(dir / "preprocessor_config.json", R"({
        "min_pixels": 16,
        "max_pixels": 256,
        "patch_size": 2,
        "merge_size": 2,
        "temporal_patch_size": 1,
        "rescale_factor": 0.00392156862745098,
        "image_mean": [0.5, 0.5, 0.5],
        "image_std": [0.5, 0.5, 0.5]
    })");
    write_synth_file(dir / "tokenizer.json", R"({
        "added_tokens": [
            {"id": 0, "content": "<unk>", "special": true},
            {"id": 2, "content": "</s>", "special": true},
            {"id": 9, "content": "<|begin_of_sentence|>", "special": true},
            {"id": 10, "content": "<|IMAGE_PLACEHOLDER|>", "special": true},
            {"id": 11, "content": "<|IMAGE_START|>", "special": true},
            {"id": 12, "content": "<|IMAGE_END|>", "special": true},
            {"id": 14, "content": "<|end_of_sentence|>", "special": true}
        ],
        "model": {
            "type": "BPE",
            "vocab": {
                "<unk>": 0, "</s>": 2, "U": 3, "s": 4, "e": 5, "r": 6, ":": 7,
                "▁": 8, "O": 15, "C": 16, "R": 17, "\n": 18, "A": 19, "i": 20, "t": 21, "a": 22, "n": 23
            },
            "merges": []
        }
    })");

    struct SynthTensor {
        std::string name;
        std::vector<uint64_t> shape;
        std::vector<uint16_t> vals;
    };
    std::vector<SynthTensor> ts;
    auto add = [&](const std::string &name, std::vector<uint64_t> shape, float val) {
        uint64_t n = 1;
        for (uint64_t d : shape) n *= d;
        SynthTensor t{name, std::move(shape), std::vector<uint16_t>(static_cast<size_t>(n))};
        for (uint64_t i = 0; i < n; ++i) {
            const float v = val + 0.001f * static_cast<float>(static_cast<int>(i % 7) - 3);
            t.vals[static_cast<size_t>(i)] = hm::ocr::kernels::f32_to_bf16(v);
        }
        ts.push_back(std::move(t));
    };
    add("visual.vision_model.embeddings.patch_embedding.weight", {8, 3, 2, 2}, 0.05f);
    add("visual.vision_model.embeddings.patch_embedding.bias", {8}, 0.0f);
    add("visual.vision_model.embeddings.position_embedding.weight", {4, 8}, 0.01f);
    add("visual.vision_model.embeddings.packing_position_embedding.weight", {16, 8}, 0.0f);
    add("visual.vision_model.encoder.layers.0.layer_norm1.weight", {8}, 1.0f);
    add("visual.vision_model.encoder.layers.0.layer_norm1.bias", {8}, 0.0f);
    add("visual.vision_model.encoder.layers.0.layer_norm2.weight", {8}, 1.0f);
    add("visual.vision_model.encoder.layers.0.layer_norm2.bias", {8}, 0.0f);
    add("visual.vision_model.encoder.layers.0.self_attn.q_proj.weight", {8, 8}, 0.05f);
    add("visual.vision_model.encoder.layers.0.self_attn.q_proj.bias", {8}, 0.0f);
    add("visual.vision_model.encoder.layers.0.self_attn.k_proj.weight", {8, 8}, 0.05f);
    add("visual.vision_model.encoder.layers.0.self_attn.k_proj.bias", {8}, 0.0f);
    add("visual.vision_model.encoder.layers.0.self_attn.v_proj.weight", {8, 8}, 0.05f);
    add("visual.vision_model.encoder.layers.0.self_attn.v_proj.bias", {8}, 0.0f);
    add("visual.vision_model.encoder.layers.0.self_attn.out_proj.weight", {8, 8}, 0.05f);
    add("visual.vision_model.encoder.layers.0.self_attn.out_proj.bias", {8}, 0.0f);
    add("visual.vision_model.encoder.layers.0.mlp.fc1.weight", {16, 8}, 0.05f);
    add("visual.vision_model.encoder.layers.0.mlp.fc1.bias", {16}, 0.0f);
    add("visual.vision_model.encoder.layers.0.mlp.fc2.weight", {8, 16}, 0.05f);
    add("visual.vision_model.encoder.layers.0.mlp.fc2.bias", {8}, 0.0f);
    add("visual.vision_model.post_layernorm.weight", {8}, 1.0f);
    add("visual.vision_model.post_layernorm.bias", {8}, 0.0f);
    add("visual.vision_model.head.probe", {1, 1, 8}, 0.0f);
    add("visual.vision_model.head.layernorm.weight", {8}, 1.0f);
    add("visual.vision_model.head.layernorm.bias", {8}, 0.0f);
    add("visual.vision_model.head.attention.in_proj_weight", {24, 8}, 0.01f);
    add("visual.vision_model.head.attention.in_proj_bias", {24}, 0.0f);
    add("visual.vision_model.head.attention.out_proj.weight", {8, 8}, 0.01f);
    add("visual.vision_model.head.attention.out_proj.bias", {8}, 0.0f);
    add("visual.vision_model.head.mlp.fc1.weight", {16, 8}, 0.01f);
    add("visual.vision_model.head.mlp.fc1.bias", {16}, 0.0f);
    add("visual.vision_model.head.mlp.fc2.weight", {8, 16}, 0.01f);
    add("visual.vision_model.head.mlp.fc2.bias", {8}, 0.0f);
    add("mlp_AR.pre_norm.weight", {8}, 1.0f);
    add("mlp_AR.pre_norm.bias", {8}, 0.0f);
    add("mlp_AR.linear_1.weight", {32, 32}, 0.02f);
    add("mlp_AR.linear_1.bias", {32}, 0.0f);
    add("mlp_AR.linear_2.weight", {8, 32}, 0.02f);
    add("mlp_AR.linear_2.bias", {8}, 0.0f);
    add("model.embed_tokens.weight", {32, 8}, 0.1f);
    add("lm_head.weight", {32, 8}, 0.01f);
    for (int j = 0; j < 8; ++j) {
        ts.back().vals[15u * 8u + static_cast<size_t>(j)] = hm::ocr::kernels::f32_to_bf16(0.5f);
    }
    add("model.norm.weight", {8}, 1.0f);
    add("model.layers.0.input_layernorm.weight", {8}, 1.0f);
    add("model.layers.0.post_attention_layernorm.weight", {8}, 1.0f);
    add("model.layers.0.self_attn.q_proj.weight", {16, 8}, 0.05f);
    add("model.layers.0.self_attn.k_proj.weight", {8, 8}, 0.05f);
    add("model.layers.0.self_attn.v_proj.weight", {8, 8}, 0.05f);
    add("model.layers.0.self_attn.o_proj.weight", {8, 16}, 0.05f);
    add("model.layers.0.mlp.gate_proj.weight", {16, 8}, 0.05f);
    add("model.layers.0.mlp.up_proj.weight", {16, 8}, 0.05f);
    add("model.layers.0.mlp.down_proj.weight", {8, 16}, 0.05f);

    std::ostringstream hdr;
    hdr << "{\"__metadata__\":{\"format\":\"pt\"}";
    uint64_t off = 0;
    for (const auto &t : ts) {
        const uint64_t nb = static_cast<uint64_t>(t.vals.size()) * 2u;
        hdr << ",\"" << t.name << "\":{\"dtype\":\"BF16\",\"shape\":[";
        for (size_t d = 0; d < t.shape.size(); ++d) {
            if (d) hdr << ",";
            hdr << t.shape[d];
        }
        hdr << "],\"data_offsets\":[" << off << "," << (off + nb) << "]}";
        off += nb;
    }
    hdr << "}";
    std::string hstr = hdr.str();
    while ((hstr.size() % 8) != 0) hstr.push_back(' ');
    std::ofstream out(dir / "model.safetensors", std::ios::binary);
    HM_CHECK(out.good());
    const uint64_t hlen = hstr.size();
    uint8_t lb[8];
    for (int i = 0; i < 8; ++i) lb[i] = static_cast<uint8_t>((hlen >> (8 * i)) & 0xffu);
    out.write(reinterpret_cast<const char *>(lb), 8);
    out.write(hstr.data(), static_cast<std::streamsize>(hstr.size()));
    for (const auto &t : ts) {
        out.write(reinterpret_cast<const char *>(t.vals.data()),
                  static_cast<std::streamsize>(t.vals.size() * 2u));
    }
    HM_CHECK(out.good());
    return dir;
}

hm_ocr_engine_t *open_synth_engine(const std::filesystem::path &dir, uint32_t dp_workers,
                                   uint32_t flags, uint32_t max_new_tokens,
                                   const hm_ocr_layout_vtable_t *layout = nullptr) {
    hm_ocr_config_t cfg{};
    cfg.abi_version = HM_OCR_ABI_VERSION;
    cfg.struct_size = sizeof(cfg);
    cfg.recognition_model_dir = dir.c_str();
    cfg.dp_workers = dp_workers;
    cfg.threads_per_worker = 1u;
    cfg.max_new_tokens = max_new_tokens;
    cfg.flags = flags;
    cfg.speculative_draft_k = 3u;
    cfg.layout = layout;
    char err[256]{};
    hm_ocr_engine_t *eng = nullptr;
    const auto st = hm_ocr_open(&cfg, &eng, err, sizeof(err));
    if (st != HM_OCR_OK) std::fprintf(stderr, "hm_ocr_open failed: %s\n", err);
    HM_CHECK(st == HM_OCR_OK && eng);
    return eng;
}

struct CropBatch {
    std::vector<std::vector<uint8_t>> pixels;
    std::vector<hm_ocr_crop_input_t> crops;
};

CropBatch make_rgb_crops(const std::vector<std::pair<uint32_t, uint32_t>> &dims,
                         const std::vector<uint32_t> &max_new) {
    CropBatch b;
    b.pixels.resize(dims.size());
    b.crops.resize(dims.size());
    for (size_t i = 0; i < dims.size(); ++i) {
        const uint32_t w = dims[i].first;
        const uint32_t h = dims[i].second;
        b.pixels[i].assign(static_cast<size_t>(w) * h * 3u,
                           static_cast<uint8_t>(32u + (i * 17u) % 200u));
        auto &c = b.crops[i];
        c.struct_size = sizeof(hm_ocr_crop_input_t);
        c.task = (i % 3u == 2u) ? HM_OCR_TASK_TABLE : HM_OCR_TASK_OCR;
        c.format = HM_OCR_PIXFMT_RGB8;
        c.data = b.pixels[i].data();
        c.data_len = b.pixels[i].size();
        c.width = w;
        c.height = h;
        c.max_new_tokens = max_new[i];
    }
    return b;
}

std::vector<ResultSnapshot> run_synth_batch(hm_ocr_engine_t *eng, uint64_t owner,
                                            const hm_ocr_crop_input_t *crops, size_t n) {
    hm_ocr_result_t *res = nullptr;
    char err[256]{};
    const auto st = hm_ocr_recognize_crops(eng, owner, crops, n, 20000u, &res, err, sizeof(err));
    if (st != HM_OCR_OK) std::fprintf(stderr, "recognize_crops failed: %s\n", err);
    HM_CHECK(st == HM_OCR_OK && res);
    HM_CHECK(hm_ocr_result_count(res) == n);
    std::vector<ResultSnapshot> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = snapshot_result(res, i);
    hm_ocr_result_free(res);
    HM_CHECK(hm_ocr_purge_owner(eng, owner, err, sizeof(err)) == HM_OCR_OK);
    return out;
}

uint32_t synth_visual_tokens(uint32_t w, uint32_t h) {
    SmartResizeResult geom{};
    std::string err;
    HM_CHECK(compute_smart_resize(h, w, 2u, 2u, 16u, 256u, geom, err) == HM_OCR_OK);
    return geom.num_visual_tokens;
}

void test_integration_serial_vs_worker_equivalence() {
    namespace fs = std::filesystem;
    const fs::path dir = create_synth_checkpoint();
    const std::vector<std::pair<uint32_t, uint32_t>> dims = {
        {4u, 8u}, {4u, 12u}, {8u, 8u}, {8u, 16u}, {12u, 12u}, {16u, 16u}};
    const std::vector<uint32_t> max_new = {2u, 3u, 4u, 5u, 6u, 7u};
    const CropBatch batch = make_rgb_crops(dims, max_new);
    const size_t n = batch.crops.size();

    hm_ocr_engine_t *eng1 = open_synth_engine(dir, 1u, HM_OCR_FLAG_PACK_N32, 6u);
    std::vector<ResultSnapshot> serial(n);
    for (size_t i = 0; i < n; ++i) {
        hm_ocr_result_t *res = nullptr;
        char err[256]{};
        const auto st =
            hm_ocr_recognize_crops(eng1, 111u, &batch.crops[i], 1u, 20000u, &res, err,
                                   sizeof(err));
        if (st != HM_OCR_OK) std::fprintf(stderr, "serial crop %zu: %s\n", i, err);
        HM_CHECK(st == HM_OCR_OK && res);
        serial[i] = snapshot_result(res, 0);
        hm_ocr_result_free(res);
        HM_CHECK(hm_ocr_purge_owner(eng1, 111u, err, sizeof(err)) == HM_OCR_OK);
        HM_CHECK(serial[i].stats.visual_tokens ==
                 synth_visual_tokens(dims[i].first, dims[i].second));
        HM_CHECK(serial[i].stats.generated_tokens == max_new[i]);
    }
    const auto one_worker = run_synth_batch(eng1, 112u, batch.crops.data(), n);
    for (size_t i = 0; i < n; ++i) check_snapshot_equal(serial[i], one_worker[i], true);
    hm_ocr_close(eng1);

    hm_ocr_engine_t *eng3 = open_synth_engine(dir, 3u, HM_OCR_FLAG_PACK_N32, 6u);
    const auto three_workers = run_synth_batch(eng3, 113u, batch.crops.data(), n);
    for (size_t i = 0; i < n; ++i) check_snapshot_equal(serial[i], three_workers[i], true);
    hm_ocr_close(eng3);

    hm_ocr_engine_t *spec1 =
        open_synth_engine(dir, 1u, HM_OCR_FLAG_PACK_N32 | HM_OCR_FLAG_ENABLE_SPECULATIVE, 6u);
    const auto spec_one = run_synth_batch(spec1, 114u, batch.crops.data(), n);
    hm_ocr_close(spec1);
    hm_ocr_engine_t *spec3 =
        open_synth_engine(dir, 3u, HM_OCR_FLAG_PACK_N32 | HM_OCR_FLAG_ENABLE_SPECULATIVE, 6u);
    const auto spec_three = run_synth_batch(spec3, 115u, batch.crops.data(), n);
    hm_ocr_close(spec3);
    for (size_t i = 0; i < n; ++i) {
        HM_CHECK(spec_one[i].text == serial[i].text);
        HM_CHECK(spec_one[i].tokens == serial[i].tokens);
        HM_CHECK(spec_three[i].text == serial[i].text);
        HM_CHECK(spec_three[i].tokens == serial[i].tokens);
        HM_CHECK(spec_three[i].stats.visual_tokens == serial[i].stats.visual_tokens);
        HM_CHECK(spec_three[i].stats.generated_tokens == serial[i].stats.generated_tokens);
    }
    fs::remove_all(dir);
    std::printf("[PASS] test_integration_serial_vs_worker_equivalence\n");
}

void test_integration_failure_and_cancel_semantics() {
    namespace fs = std::filesystem;
    const fs::path dir = create_synth_checkpoint();
    hm_ocr_engine_t *eng = open_synth_engine(dir, 3u, HM_OCR_FLAG_PACK_N32, 6u);
    std::vector<uint8_t> img8(8u * 8u * 3u, 90u);
    std::vector<uint8_t> img12(12u * 12u * 3u, 140u);
    auto fill_rgb = [](hm_ocr_crop_input_t &c, std::vector<uint8_t> &buf, uint32_t w,
                       uint32_t h, uint32_t max_new) {
        c = hm_ocr_crop_input_t{};
        c.struct_size = sizeof(hm_ocr_crop_input_t);
        c.task = HM_OCR_TASK_OCR;
        c.format = HM_OCR_PIXFMT_RGB8;
        c.data = buf.data();
        c.data_len = buf.size();
        c.width = w;
        c.height = h;
        c.max_new_tokens = max_new;
    };
    hm_ocr_crop_input_t crops[3]{};
    fill_rgb(crops[0], img8, 8u, 8u, 4u);
    const uint8_t bad[16] = {'B', 'A', 'D', 'M', 'A', 'G', 'I', 'C', 1, 2, 3, 4, 5, 6, 7, 8};
    crops[1].struct_size = sizeof(hm_ocr_crop_input_t);
    crops[1].task = HM_OCR_TASK_OCR;
    crops[1].format = HM_OCR_PIXFMT_ENCODED;
    crops[1].data = bad;
    crops[1].data_len = sizeof(bad);
    crops[1].max_new_tokens = 4u;
    fill_rgb(crops[2], img12, 12u, 12u, 4u);

    hm_ocr_result_t *res = nullptr;
    char err[256]{};
    const auto st = hm_ocr_recognize_crops(eng, 501u, crops, 3u, 20000u, &res, err, sizeof(err));
    HM_CHECK(st == HM_OCR_ERR_INVALID);
    HM_CHECK(res == nullptr && err[0] != '\0');
    HM_CHECK(hm_ocr_recognize_crops(eng, 501u, &crops[0], 1u, 20000u, &res, err, sizeof(err)) ==
             HM_OCR_OK && res);
    hm_ocr_result_free(res);
    HM_CHECK(hm_ocr_purge_owner(eng, 501u, err, sizeof(err)) == HM_OCR_OK);

    hm_ocr_crop_input_t too_long = crops[0];
    too_long.max_new_tokens = 2000u; // exceeds tiny model max_position_embeddings = 1024
    HM_CHECK(hm_ocr_recognize_crops(eng, 501u, &too_long, 1u, 20000u, &res, err, sizeof(err)) ==
             HM_OCR_ERR_INVALID);
    HM_CHECK(res == nullptr && err[0] != '\0');
    HM_CHECK(hm_ocr_recognize_crops(eng, 501u, &crops[0], 1u, 20000u, &res, err, sizeof(err)) ==
             HM_OCR_OK && res);
    hm_ocr_result_free(res);
    HM_CHECK(hm_ocr_purge_owner(eng, 501u, err, sizeof(err)) == HM_OCR_OK);

    std::vector<uint8_t> slow_img(8u * 8u * 3u, 200u);
    hm_ocr_crop_input_t slow_crops[4]{};
    for (auto &c : slow_crops) fill_rgb(c, slow_img, 8u, 8u, 300u);
    HM_CHECK(hm_ocr_set_pacing(eng, 0.00005f, 0u) == HM_OCR_OK);
    std::atomic<bool> started{false};
    std::atomic<hm_ocr_status_t> async_st{HM_OCR_OK};
    std::thread worker([&]() {
        hm_ocr_result_t *local_res = nullptr;
        char lerr[256]{};
        started.store(true, std::memory_order_release);
        const auto s =
            hm_ocr_recognize_crops(eng, 502u, slow_crops, 4u, 20000u, &local_res, lerr,
                                   sizeof(lerr));
        if (local_res) hm_ocr_result_free(local_res);
        async_st.store(s, std::memory_order_release);
    });
    while (!started.load(std::memory_order_acquire)) std::this_thread::yield();
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    HM_CHECK(hm_ocr_purge_owner(eng, 502u, err, sizeof(err)) == HM_OCR_OK);
    worker.join();
    HM_CHECK(async_st.load(std::memory_order_acquire) == HM_OCR_ERR_CANCELLED);
    HM_CHECK(hm_ocr_set_pacing(eng, 0.0f, 0u) == HM_OCR_OK);
    HM_CHECK(hm_ocr_recognize_crops(eng, 502u, &crops[0], 1u, 20000u, &res, err, sizeof(err)) ==
             HM_OCR_OK && res);
    hm_ocr_result_free(res);
    HM_CHECK(hm_ocr_purge_owner(eng, 502u, err, sizeof(err)) == HM_OCR_OK);
    hm_ocr_close(eng);
    fs::remove_all(dir);
    std::printf("[PASS] test_integration_failure_and_cancel_semantics\n");
}

struct OrderLayoutCtx {
    int detect_calls = 0;
    int release_calls = 0;
    uint64_t last_purged_owner = 0u;
};

struct OrderLayoutToken {
    std::vector<hm_ocr_layout_region_t> regions;
    std::vector<uint8_t> rectified;
};

hm_ocr_layout_region_t order_region(uint32_t ro, float x0, float y0, float x1, float y1) {
    hm_ocr_layout_region_t r{};
    r.reading_order = ro;
    r.class_id = 22u;
    r.suggested_task = HM_OCR_TASK_OCR;
    r.score = 0.9f;
    r.bbox_xyxy[0] = x0;
    r.bbox_xyxy[1] = y0;
    r.bbox_xyxy[2] = x1;
    r.bbox_xyxy[3] = y1;
    return r;
}

hm_ocr_status_t order_detect_page(void *ctx, uint64_t owner_id, const uint8_t *rgb,
                                  uint32_t width, uint32_t height, uint32_t stride_bytes,
                                  uint32_t timeout_ms, const hm_ocr_layout_region_t **out_regions,
                                  size_t *out_count, void **out_token, char *err, size_t err_len) {
    (void)rgb;
    (void)width;
    (void)height;
    (void)stride_bytes;
    (void)timeout_ms;
    (void)err;
    (void)err_len;
    HM_CHECK(owner_id != 0u);
    auto *c = static_cast<OrderLayoutCtx *>(ctx);
    c->detect_calls++;
    auto *tok = new OrderLayoutToken();
    tok->rectified.assign(16u * 16u * 3u, 100u);
    auto r0 = order_region(0u, 0.0f, 0.0f, 12.0f, 12.0f);
    auto r1 = order_region(1u, 20.0f, 0.0f, 28.0f, 12.0f);
    auto r2 = order_region(2u, 40.0f, 0.0f, 56.0f, 16.0f);
    r2.is_rectified = 1u;
    r2.rectified_rgb = tok->rectified.data();
    r2.rectified_width = 16u;
    r2.rectified_height = 16u;
    r2.rectified_stride = 48u;
    auto r3 = order_region(3u, 60.0f, 0.0f, 68.0f, 4.0f);
    // Deliberately scrambled provider order.
    tok->regions.push_back(r3);
    tok->regions.push_back(r1);
    tok->regions.push_back(r0);
    tok->regions.push_back(r2);
    *out_regions = tok->regions.data();
    *out_count = tok->regions.size();
    *out_token = tok;
    return HM_OCR_OK;
}

void order_release_regions(void *ctx, void *token) {
    auto *c = static_cast<OrderLayoutCtx *>(ctx);
    c->release_calls++;
    delete static_cast<OrderLayoutToken *>(token);
}

hm_ocr_status_t order_purge_owner(void *ctx, uint64_t owner_id, char *err, size_t err_len) {
    (void)err;
    (void)err_len;
    static_cast<OrderLayoutCtx *>(ctx)->last_purged_owner = owner_id;
    return HM_OCR_OK;
}

void test_integration_page_ordering_and_layout() {
    namespace fs = std::filesystem;
    const fs::path dir = create_synth_checkpoint();
    OrderLayoutCtx lctx;
    hm_ocr_layout_vtable_t vtable{};
    vtable.abi_version = HM_OCR_ABI_VERSION;
    vtable.struct_size = sizeof(vtable);
    vtable.ctx = &lctx;
    vtable.detect_page = order_detect_page;
    vtable.release_regions = order_release_regions;
    vtable.purge_owner = order_purge_owner;

    hm_ocr_engine_t *eng =
        open_synth_engine(dir, 3u, HM_OCR_FLAG_PACK_N32, 6u, &vtable);
    constexpr uint32_t page_w = 80u;
    constexpr uint32_t page_h = 20u;
    constexpr uint32_t page_stride = page_w * 3u;
    std::vector<uint8_t> page(static_cast<size_t>(page_w) * page_h * 3u, 128u);
    hm_ocr_crop_input_t page_in{};
    page_in.struct_size = sizeof(page_in);
    page_in.task = HM_OCR_TASK_OCR;
    page_in.format = HM_OCR_PIXFMT_RGB8;
    page_in.data = page.data();
    page_in.data_len = page.size();
    page_in.width = page_w;
    page_in.height = page_h;
    page_in.max_new_tokens = 5u;

    hm_ocr_result_t *res = nullptr;
    char err[256]{};
    HM_CHECK(hm_ocr_parse_page(eng, 301u, &page_in, 20000u, &res, err, sizeof(err)) ==
             HM_OCR_OK);
    HM_CHECK(res != nullptr && hm_ocr_result_count(res) == 4u);
    HM_CHECK(lctx.detect_calls == 1 && lctx.release_calls == 1);

    struct RefCrop {
        uint32_t w;
        uint32_t h;
    };
    const RefCrop refs[4] = {{12u, 12u}, {8u, 12u}, {16u, 16u}, {8u, 4u}};
    for (size_t i = 0; i < 4u; ++i) {
        hm_ocr_layout_region_t region{};
        HM_CHECK(hm_ocr_result_region(res, i, &region) == HM_OCR_OK);
        HM_CHECK(region.reading_order == i);
        HM_CHECK(region.bbox_xyxy[2] - region.bbox_xyxy[0] ==
                 static_cast<float>(refs[i].w));
        HM_CHECK(region.bbox_xyxy[3] - region.bbox_xyxy[1] ==
                 static_cast<float>(refs[i].h));
        HM_CHECK(region.rectified_rgb == nullptr);
        auto snap = snapshot_result(res, i);
        HM_CHECK(snap.stats.visual_tokens == synth_visual_tokens(refs[i].w, refs[i].h));
        HM_CHECK(snap.stats.generated_tokens == 5u);
    }

    // Serial reference: recognize each region's crop individually in reading order.
    std::vector<std::vector<uint8_t>> ref_bufs(4u);
    for (size_t i = 0; i < 4u; ++i) {
        if (i == 2u) {
            ref_bufs[i].assign(16u * 16u * 3u, 100u);
        } else {
            uint32_t x = 0u;
            if (i == 1u) x = 20u;
            if (i == 3u) x = 60u;
            const uint32_t w = refs[i].w;
            const uint32_t h = refs[i].h;
            ref_bufs[i].resize(static_cast<size_t>(w) * h * 3u);
            for (uint32_t row = 0; row < h; ++row) {
                std::memcpy(&ref_bufs[i][static_cast<size_t>(row) * w * 3u],
                            &page[(static_cast<size_t>(row) * page_stride) + x * 3u],
                            static_cast<size_t>(w) * 3u);
            }
        }
        hm_ocr_crop_input_t ci{};
        ci.struct_size = sizeof(ci);
        ci.task = HM_OCR_TASK_OCR;
        ci.format = HM_OCR_PIXFMT_RGB8;
        ci.data = ref_bufs[i].data();
        ci.data_len = ref_bufs[i].size();
        ci.width = refs[i].w;
        ci.height = refs[i].h;
        ci.max_new_tokens = 5u;
        hm_ocr_result_t *sref = nullptr;
        const auto st =
            hm_ocr_recognize_crops(eng, 302u, &ci, 1u, 20000u, &sref, err, sizeof(err));
        if (st != HM_OCR_OK) std::fprintf(stderr, "page ref crop %zu: %s\n", i, err);
        HM_CHECK(st == HM_OCR_OK && sref);
        const auto ref_snap = snapshot_result(sref, 0);
        hm_ocr_result_free(sref);
        HM_CHECK(hm_ocr_purge_owner(eng, 302u, err, sizeof(err)) == HM_OCR_OK);
        const auto page_snap = snapshot_result(res, i);
        check_snapshot_equal(ref_snap, page_snap, true);
    }
    hm_ocr_result_free(res);
    HM_CHECK(hm_ocr_purge_owner(eng, 301u, err, sizeof(err)) == HM_OCR_OK);
    HM_CHECK(lctx.last_purged_owner == 301u);
    hm_ocr_close(eng);
    fs::remove_all(dir);
    std::printf("[PASS] test_integration_page_ordering_and_layout\n");
}

} // namespace

int main() {
    test_d1_roofline_mac_and_kv_parity();
    test_w1_to_w4_3node_plans();
    test_heterogeneous_page_balances_vs_round_robin_and_is_deterministic();
    test_rank_admission_remote_gate_and_headroom_floor();
    test_owner_separation_cancellation_and_malformed_outcomes();
    test_build_crop_specs_from_c_inputs();
    test_encoded_visual_token_bound_is_conservative();
    test_batches_partition_and_respect_bounds();
    test_local_binding_and_exec_order_equivalence();
    test_integration_serial_vs_worker_equivalence();
    test_integration_failure_and_cancel_semantics();
    test_integration_page_ordering_and_layout();
    std::printf("ALL crop_plan tests passed.\n");
    return 0;
}
