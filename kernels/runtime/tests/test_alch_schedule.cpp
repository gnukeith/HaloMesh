// Exhaustive + boundary + fuzz host tests for ALCH mixed-batch scheduling,
// ITL conservation preconditions, ProjectionSlice shape audit, Sarathi erosion,
// PrefillState suspension isolation, and tight exact YOCO cones.

#include "halomesh_alch.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <initializer_list>

namespace {

int g_checks = 0;
int g_failures = 0;

#define CHECK(cond)                                                               \
    do {                                                                          \
        ++g_checks;                                                               \
        if (!(cond)) {                                                            \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);  \
            ++g_failures;                                                         \
        }                                                                         \
    } while (0)

constexpr uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;
constexpr uint64_t kMiB = 1024ULL * 1024ULL;

hm_alch_gate_input_t make_passing_gate() {
    hm_alch_gate_input_t g{};
    g.explicit_enable = 1;
    g.canonical_parity_proven = 1;
    g.has_real_decode_measurement = 1;
    g.has_real_memory_probe = 1;
    g.measured_decode_step_ms = 42.0;
    g.max_decode_step_ms = 55.0;
    g.target_itl_cap_ms = 72.0;
    g.suspension_arena_bytes = 48u * kMiB;
    g.real_avail_bytes[0] = 4u * kGiB;
    g.real_avail_bytes[1] = 4u * kGiB;
    g.real_avail_bytes[2] = 4u * kGiB;
    return g;
}

void test_precondition_gates() {
    /* Default zero-initialized input MUST fail closed with all expected bits. */
    hm_alch_gate_input_t def{};
    hm_alch_gate_verdict_t v{};
    CHECK(hm_alch_check_preconditions(&def, &v) == HM_ALCH_OK);
    CHECK(v.enabled == 0);
    CHECK((v.block_mask & HM_ALCH_BLOCK_DISABLED) != 0u);
    CHECK((v.block_mask & HM_ALCH_BLOCK_PARITY_UNPROVEN) != 0u);
    CHECK((v.block_mask & HM_ALCH_BLOCK_NO_DECODE_MEASUREMENT) != 0u);
    CHECK((v.block_mask & HM_ALCH_BLOCK_ARENA_UNRESERVED) != 0u);
    CHECK((v.block_mask & HM_ALCH_BLOCK_NO_MEM_PROBE) != 0u);
    CHECK((v.block_mask & HM_ALCH_BLOCK_MEM_HEADROOM_FLOOR) != 0u);

    /* Live cluster decode speeds (83.2 ms and 87.2 ms) violate ITL conservation (rho > 1). */
    for (double live_dec : {83.2, 87.2, 105.0}) {
        hm_alch_gate_input_t g = make_passing_gate();
        g.measured_decode_step_ms = live_dec;
        CHECK(hm_alch_check_preconditions(&g, &v) == HM_ALCH_OK);
        CHECK(v.enabled == 0);
        CHECK(v.rho > 1.0);
        CHECK(v.headroom_ms == 0.0);
        CHECK((v.block_mask & HM_ALCH_BLOCK_DECODE_CONSERVATION_VIOLATED) != 0u);
        CHECK((v.block_mask & HM_ALCH_BLOCK_DECODE_TOO_SLOW) != 0u);
    }

    /* Decode between max_decode_step_ms (55) and cap (72), e.g. 62 ms => STILL BLOCKED. */
    {
        hm_alch_gate_input_t g = make_passing_gate();
        g.measured_decode_step_ms = 62.0;
        CHECK(hm_alch_check_preconditions(&g, &v) == HM_ALCH_OK);
        CHECK(v.enabled == 0);
        CHECK(v.rho < 1.0);
        CHECK((v.block_mask & HM_ALCH_BLOCK_DECODE_CONSERVATION_VIOLATED) == 0u);
        CHECK(v.block_mask == HM_ALCH_BLOCK_DECODE_TOO_SLOW);
    }

    /* Removing canonical parity proof blocks activation even at T_dec = 42 ms. */
    {
        hm_alch_gate_input_t g = make_passing_gate();
        g.canonical_parity_proven = 0;
        CHECK(hm_alch_check_preconditions(&g, &v) == HM_ALCH_OK);
        CHECK(v.enabled == 0 && v.block_mask == HM_ALCH_BLOCK_PARITY_UNPROVEN);
    }

    /* Arena < 48 MiB blocks activation. */
    {
        hm_alch_gate_input_t g = make_passing_gate();
        g.suspension_arena_bytes = 48u * kMiB - 1u;
        CHECK(hm_alch_check_preconditions(&g, &v) == HM_ALCH_OK);
        CHECK(v.enabled == 0 && v.block_mask == HM_ALCH_BLOCK_ARENA_UNRESERVED);
    }

    /* Strict > 3 GiB memory headroom boundary after 48 MiB arena + concurrent workloads. */
    {
        hm_alch_gate_input_t g = make_passing_gate();
        g.real_avail_bytes[1] = 3u * kGiB + 48u * kMiB; /* post == exact 3 GiB => BLOCK */
        CHECK(hm_alch_check_preconditions(&g, &v) == HM_ALCH_OK);
        CHECK(v.enabled == 0 && v.headroom_ok[1] == 0);
        CHECK(v.block_mask == HM_ALCH_BLOCK_MEM_HEADROOM_FLOOR);

        g.real_avail_bytes[1] = 3u * kGiB + 48u * kMiB + 1u; /* post == 3 GiB + 1 B => PASS */
        CHECK(hm_alch_check_preconditions(&g, &v) == HM_ALCH_OK);
        CHECK(v.enabled == 1 && v.block_mask == HM_ALCH_BLOCK_NONE);
        CHECK(std::fabs(v.rho - (42.0 / 72.0)) < 1e-9);
        CHECK(std::fabs(v.headroom_ms - 30.0) < 1e-9);
    }
}

void test_shape_audit_and_sarathi_erosion() {
    /* Verify exact ProjectionSlice::launch mirror against A3_roofline.py table. */
    CHECK(hm_alch_projection_launch(4096u, 4096u, 0) == 4096u);
    CHECK(hm_alch_projection_launch(1024u, 4096u, 0) == 1024u);
    CHECK(hm_alch_projection_launch(1031u, 4096u, 0) == 1031u);
    CHECK(hm_alch_projection_launch(16u, 4096u, 0) == 17u);
    CHECK(hm_alch_projection_launch(16u, 4096u, 1) == 65u);
    CHECK(hm_alch_projection_launch(64u, 4096u, 1) == 65u);
    CHECK(hm_alch_projection_launch(65u, 4096u, 1) == 65u);

    hm_alch_shape_audit_t a{};
    CHECK(hm_alch_audit_mixed_shape(1024u, 7u, 4096u, 0, &a) == HM_ALCH_OK);
    CHECK(a.canonical_launch == 4096u && a.prefill_only_launch == 1024u && a.fused_launch == 1031u);
    CHECK(a.matches_canonical_prefill == 0 && a.matches_canonical_fused == 0);
    CHECK(a.requires_parity_proof == 1);

    /* Exact MoE sparsity erosion anchors from A3 section 3.6. */
    const double u_16 = hm_alch_moe_expected_experts(7u + 16u);
    const double u_64 = hm_alch_moe_expected_experts(7u + 64u);
    const double u_256 = hm_alch_moe_expected_experts(7u + 256u);
    CHECK(std::fabs(u_16 - 116.1) < 0.2);
    CHECK(std::fabs(u_64 - 257.6) < 0.2);
    CHECK(std::fabs(u_256 - 377.7) < 0.2);

    const double extra_16 = hm_alch_sarathi_extra_4k_gb(16u, 7u);
    const double extra_64 = hm_alch_sarathi_extra_4k_gb(64u, 7u);
    const double extra_1024 = hm_alch_sarathi_extra_4k_gb(1024u, 7u);
    CHECK(extra_16 > 3000.0 && extra_64 > 2200.0 && extra_1024 < 300.0);
}

void test_overlap_and_alch_planners() {
    /* Parity-safe overlap rejects small Sarathi chunks and vision > 512. */
    hm_alch_overlap_input_t oi{};
    oi.measured_decode_step_ms = 45.0;
    oi.pending_prefill_tokens = 4096u;
    oi.active_decoders = 6u;
    oi.requested_chunk_rows = 64u;
    hm_alch_overlap_plan_t op{};
    CHECK(hm_alch_plan_overlap_step(&oi, &op) == HM_ALCH_E_INVALID);

    oi.has_vision_rows = 1;
    oi.requested_chunk_rows = 513u; /* latent expansion cliff */
    CHECK(hm_alch_plan_overlap_step(&oi, &op) == HM_ALCH_E_INVALID);

    oi.requested_chunk_rows = 512u;
    CHECK(hm_alch_plan_overlap_step(&oi, &op) == HM_ALCH_OK);
    CHECK(op.mode == HM_ALCH_MODE_PARITY_SAFE_OVERLAP && op.chunk_rows == 512u &&
          op.separate_launch_shapes == 1 && op.can_meet_75ms_itl == 1);

    /* At live 87.1 ms decode, overlap stays parity-safe but honestly reports ITL wall. */
    oi.has_vision_rows = 0;
    oi.measured_decode_step_ms = 87.1;
    oi.requested_chunk_rows = 4096u;
    CHECK(hm_alch_plan_overlap_step(&oi, &op) == HM_ALCH_OK);
    CHECK(op.can_meet_75ms_itl == 0 && op.expected_p99_floor_ms >= 87.1);

    /* ALCH fused planner: fails closed when decode is live 83.2 ms. */
    hm_alch_fused_step_input_t fi{};
    fi.gate = make_passing_gate();
    fi.gate.measured_decode_step_ms = 83.2;
    fi.pending_prefill_tokens = 4096u;
    fi.active_decoders = 6u;
    fi.current_layer = 0u;
    hm_alch_fused_step_plan_t fp{};
    CHECK(hm_alch_plan_fused_step(&fi, &fp) == HM_ALCH_E_BLOCKED);
    CHECK(fp.mode == HM_ALCH_MODE_DISABLED && fp.layers_this_step == 0u);

    /* Rejects c=2048 text chunk (Engram 84.9 ms / idx20 102.1 ms breach per A3 section 6.9). */
    fi.gate = make_passing_gate();
    fi.requested_chunk_rows = 2048u;
    CHECK(hm_alch_plan_fused_step(&fi, &fp) == HM_ALCH_E_BLOCKED);
    CHECK((fp.verdict.block_mask & HM_ALCH_BLOCK_UNSAFE_SHAPE) != 0u);

    /* Passing gate at T_dec = 42 ms, c = 1024, normal layer 0: headroom 30 ms => g = 3 layers. */
    fi.requested_chunk_rows = 1024u;
    fi.current_layer = 0u;
    CHECK(hm_alch_plan_fused_step(&fi, &fp) == HM_ALCH_OK);
    CHECK(fp.mode == HM_ALCH_MODE_LAYERED_FUSION && fp.chunk_rows == 1024u);
    CHECK(fp.layers_this_step == 2u || fp.layers_this_step == 3u);
    /* Layer 1 is Engram => stops at layer 1 (layers 0,1 => 2 layers, <= 72 ms). */
    CHECK(fp.layers_this_step == 2u);
    CHECK(fp.projected_step_ms <= 72.0);

    /* Normal non-Engram layer 2 => g = 3 layers (3 * 9.92 = 29.76 ms <= 30.0 ms => 71.76 ms). */
    fi.current_layer = 2u;
    CHECK(hm_alch_plan_fused_step(&fi, &fp) == HM_ALCH_OK);
    CHECK(fp.layers_this_step == 3u);
    CHECK(fp.projected_step_ms <= 72.0);

    /* Vision fused chunk capped at 512; 513 rejected. */
    fi.has_vision_rows = 1;
    fi.requested_chunk_rows = 513u;
    CHECK(hm_alch_plan_fused_step(&fi, &fp) == HM_ALCH_E_BLOCKED);
    fi.requested_chunk_rows = 512u;
    CHECK(hm_alch_plan_fused_step(&fi, &fp) == HM_ALCH_OK);
    CHECK(fp.chunk_rows == 512u && fp.projected_step_ms <= 72.0);
}

void test_prefill_fsm_and_tight_yoco() {
    hm_alch_prefill_fsm_t fsm{};
    hm_alch_fsm_init(&fsm);
    CHECK(fsm.state == HM_ALCH_PREFILL_IDLE);
    CHECK(hm_alch_fsm_transition(&fsm, HM_ALCH_PREFILL_SUSPENDED, 1u, 10u, 1024u) ==
          HM_ALCH_E_BAD_TRANSITION);
    CHECK(hm_alch_fsm_transition(&fsm, HM_ALCH_PREFILL_NEW, 42u, 0u, 1024u) == HM_ALCH_OK);
    CHECK(hm_alch_fsm_transition(&fsm, HM_ALCH_PREFILL_BUDGETED, 42u, 0u, 1024u) == HM_ALCH_OK);
    CHECK(hm_alch_fsm_transition(&fsm, HM_ALCH_PREFILL_SUSPENDED, 42u, 12u, 1024u) == HM_ALCH_OK);
    CHECK(fsm.arena_reserved == 1 && fsm.arena_generation == 1u);

    /* Isolation: decode for another seq NOT writing arena is OK; same seq or arena write forbidden. */
    CHECK(hm_alch_fsm_decode_isolation_ok(&fsm, 99u, 0) == 1);
    CHECK(hm_alch_fsm_decode_isolation_ok(&fsm, 99u, 1) == 0);
    CHECK(hm_alch_fsm_decode_isolation_ok(&fsm, 42u, 0) == 0);

    /* Wrong seq_id cannot resume suspended prefill. */
    CHECK(hm_alch_fsm_transition(&fsm, HM_ALCH_PREFILL_BUDGETED, 99u, 12u, 1024u) ==
          HM_ALCH_E_BAD_TRANSITION);
    CHECK(hm_alch_fsm_transition(&fsm, HM_ALCH_PREFILL_BUDGETED, 42u, 12u, 1024u) == HM_ALCH_OK);
    CHECK(hm_alch_fsm_transition(&fsm, HM_ALCH_PREFILL_DONE, 42u, 40u, 1024u) == HM_ALCH_OK);
    CHECK(fsm.arena_reserved == 0);
    CHECK(hm_alch_fsm_transition(&fsm, HM_ALCH_PREFILL_IDLE, 0u, 0u, 0u) == HM_ALCH_OK);

    /* Tight exact YOCO cone anchors (A3 section 4.6). */
    CHECK(hm_alch_tight_yoco_layer39_full_rows(4096u) == 1u);
    CHECK(hm_alch_tight_yoco_late_row_layers(4096u) == HM_ALCH_TIGHT_YOCO_4K_ROW_LAYERS);
    CHECK(HM_ALCH_TIGHT_YOCO_4K_ROW_LAYERS == 21736u);
    const double min_p = hm_alch_prefix_cut_min_reuse_prob();
    CHECK(min_p > 0.300 && min_p < 0.301);
    CHECK(hm_alch_prefix_cut_worthwhile(0.30) == 0);
    CHECK(hm_alch_prefix_cut_worthwhile(0.31) == 1);
    CHECK(hm_alch_prefix_cut_worthwhile(-0.1) == 0);
    CHECK(hm_alch_prefix_cut_worthwhile(1.1) == 0);
    CHECK(hm_alch_prefix_cut_worthwhile(NAN) == 0);
}

uint64_t xorshift64(uint64_t &s) {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
}

void test_fuzz_invariants() {
    /* Null-pointer and invalid-argument fail-closed checks. */
    hm_alch_gate_verdict_t v{};
    hm_alch_gate_input_t bad = make_passing_gate();
    CHECK(hm_alch_check_preconditions(nullptr, &v) == HM_ALCH_E_INVALID);
    CHECK(hm_alch_check_preconditions(&bad, nullptr) == HM_ALCH_E_INVALID);
    bad.max_decode_step_ms = 72.0; /* must be strictly < target_itl_cap_ms */
    CHECK(hm_alch_check_preconditions(&bad, &v) == HM_ALCH_E_INVALID);
    bad.max_decode_step_ms = NAN;
    CHECK(hm_alch_check_preconditions(&bad, &v) == HM_ALCH_E_INVALID);

    hm_alch_shape_audit_t sa{};
    CHECK(hm_alch_audit_mixed_shape(1024u, 7u, 0u, 0, &sa) == HM_ALCH_E_INVALID);
    CHECK(hm_alch_audit_mixed_shape(UINT32_MAX, 1u, 4096u, 0, &sa) == HM_ALCH_E_INVALID);

    hm_alch_overlap_plan_t op{};
    CHECK(hm_alch_plan_overlap_step(nullptr, &op) == HM_ALCH_E_INVALID);
    hm_alch_fused_step_plan_t fp{};
    CHECK(hm_alch_plan_fused_step(nullptr, &fp) == HM_ALCH_E_INVALID);
    CHECK(hm_alch_fsm_decode_isolation_ok(nullptr, 1u, 0) == 0);

    /* 4,096 randomized gate + fused-step + overlap property trials. */
    uint64_t rng = 0xA3C0DE172026ULL;
    for (int i = 0; i < 4096; ++i) {
        hm_alch_fused_step_input_t fi{};
        fi.gate.explicit_enable = static_cast<int>(xorshift64(rng) & 1u);
        fi.gate.canonical_parity_proven = static_cast<int>(xorshift64(rng) & 1u);
        fi.gate.has_real_decode_measurement = static_cast<int>((xorshift64(rng) % 5u) != 0u);
        fi.gate.has_real_memory_probe = static_cast<int>((xorshift64(rng) % 5u) != 0u);
        fi.gate.measured_decode_step_ms =
            static_cast<double>(xorshift64(rng) % 1200u) * 0.1; /* 0.0 .. 119.9 ms */
        fi.gate.max_decode_step_ms = 55.0;
        fi.gate.target_itl_cap_ms = 72.0;
        fi.gate.suspension_arena_bytes = (xorshift64(rng) % 96u) * kMiB;
        for (uint32_t r = 0; r < HM_ALCH_WORLD_SIZE; ++r) {
            fi.gate.real_avail_bytes[r] = (xorshift64(rng) % 10u) * kGiB +
                                          (xorshift64(rng) % 256u) * kMiB;
            fi.gate.concurrent_workload_bytes[r] = (xorshift64(rng) % 4u) * kGiB;
        }
        fi.pending_prefill_tokens = 1u + static_cast<uint32_t>(xorshift64(rng) % 8192u);
        fi.active_decoders = 1u + static_cast<uint32_t>(xorshift64(rng) % 16u);
        fi.current_layer = static_cast<uint32_t>(xorshift64(rng) % HM_ALCH_LAYERS);
        fi.has_vision_rows = static_cast<int>(xorshift64(rng) & 1u);
        const uint32_t chunks[6] = {0u, 64u, 512u, 513u, 1024u, 2048u};
        fi.requested_chunk_rows = chunks[xorshift64(rng) % 6u];
        fi.prompt_total_tokens = (xorshift64(rng) & 1u) ? 4096u : 65536u;

        hm_alch_status_t st = hm_alch_plan_fused_step(&fi, &fp);
        CHECK(st == HM_ALCH_OK || st == HM_ALCH_E_BLOCKED);
        if (st == HM_ALCH_OK) {
            CHECK(fp.mode == HM_ALCH_MODE_LAYERED_FUSION);
            CHECK(fp.verdict.enabled == 1 && fp.verdict.block_mask == 0u);
            CHECK(fi.gate.explicit_enable == 1 && fi.gate.canonical_parity_proven == 1);
            CHECK(fi.gate.measured_decode_step_ms > 0.0 &&
                  fi.gate.measured_decode_step_ms <= 55.0);
            CHECK(fp.projected_step_ms <= 72.0 + 1e-9);
            CHECK(fp.layers_this_step >= 1u && fp.layers_this_step <= 3u);
            CHECK(fi.current_layer + fp.layers_this_step <= HM_ALCH_LAYERS);
            if (fi.has_vision_rows) {
                CHECK(fp.chunk_rows <= HM_ALCH_VISION_MAX_CHUNK_ROWS);
            } else {
                CHECK(fp.chunk_rows <= HM_ALCH_TEXT_CHUNK_ROWS);
            }
            for (uint32_t r = 0; r < HM_ALCH_WORLD_SIZE; ++r) {
                CHECK(fp.verdict.headroom_ok[r] == 1);
                CHECK(fp.verdict.post_avail_bytes[r] >
                      static_cast<int64_t>(HM_ALCH_HARD_HEADROOM_FLOOR_BYTES));
            }
        } else {
            CHECK(fp.mode == HM_ALCH_MODE_DISABLED);
            CHECK(fp.layers_this_step == 0u && fp.chunk_rows == 0u);
            CHECK(fp.verdict.enabled == 0 && fp.verdict.block_mask != 0u);
        }
    }
}

}  // namespace

int main() {
    test_precondition_gates();
    test_shape_audit_and_sarathi_erosion();
    test_overlap_and_alch_planners();
    test_prefill_fsm_and_tight_yoco();
    test_fuzz_invariants();
    std::printf("alch_schedule_tests: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
