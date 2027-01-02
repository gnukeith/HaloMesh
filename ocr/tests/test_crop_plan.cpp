#include "crop_plan.hpp"
#include "test_common.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <string>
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

} // namespace

int main() {
    test_d1_roofline_mac_and_kv_parity();
    test_w1_to_w4_3node_plans();
    test_heterogeneous_page_balances_vs_round_robin_and_is_deterministic();
    test_rank_admission_remote_gate_and_headroom_floor();
    test_owner_separation_cancellation_and_malformed_outcomes();
    test_build_crop_specs_from_c_inputs();
    std::printf("ALL crop_plan tests passed.\n");
    return 0;
}
