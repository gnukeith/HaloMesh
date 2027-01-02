#include "bench_check.hpp"
#include "../hip/occupancy.hpp"
#include "../hip/selection.hpp"
#include <cstdio>
#include <vector>

static void check_ceil24_and_18829() {
    if (hm::ceil24(0) != 0 || hm::ceil24(1) != 24 || hm::ceil24(24) != 24 ||
        hm::ceil24(25) != 48 || hm::ceil24(152) != 168 || hm::ceil24(153) != 168 ||
        hm::ceil24(168) != 168)
        fail("ceil24 rounding");

    /* Verified gfx1151 4-wall roofline points (256-thread blocks, 20 WGPs). */
    if (hm::wgs_per_wgp(96, 0, 256) != 8 || hm::wgs_per_wgp(120, 21760, 256) != 6 ||
        hm::wgs_per_wgp(128, 26112, 256) != 5 || hm::wgs_per_wgp(144, 26112, 256) != 5 ||
        hm::wgs_per_wgp(152, 26112, 256) != 4 || hm::wgs_per_wgp(153, 0, 256) != 4 ||
        hm::wgs_per_wgp(168, 32768, 256) != 4)
        fail("4-wall ceil24 occupancy points");

    /* LDS boundaries: 26,112 B -> 5 WGs/WGP; 32 KiB -> 4; 64 KiB -> 2; >64 KiB -> 0. */
    if (hm::wgs_per_wgp(96, 26112, 256) != 5 || hm::wgs_per_wgp(96, 32768, 256) != 4 ||
        hm::wgs_per_wgp(96, 65536, 256) != 2 || hm::wgs_per_wgp(96, 65537, 256) != 0)
        fail("LDS cap boundaries");

    /* Invalid thread counts fail closed to 0. */
    if (hm::wgs_per_wgp(96, 0, 0) != 0 || hm::wgs_per_wgp(96, 0, 16) != 0 ||
        hm::wgs_per_wgp(96, 0, 1056) != 0)
        fail("invalid thread counts");

    /* Exhaustive sweep VGPR 1..256 for 256-thread blocks: exact ROCm #18829 bands. */
    std::vector<uint32_t> traps;
    for (uint32_t v = 1; v <= 256; ++v) {
        const uint32_t true_wgs = hm::wgs_per_wgp(v, 0, 256);
        const uint32_t bug8_wgs = hm::buggy_granule8_wgs_per_wgp(v, 0, 256);
        if (true_wgs > bug8_wgs) fail("ceil24 exceeded granule-8");
        if (hm::is_rocm_18829_trap(v, 0, 256)) traps.push_back(v);
    }
    std::vector<uint32_t> expected;
    for (uint32_t v = 97; v <= 104; ++v) expected.push_back(v);
    for (uint32_t v = 121; v <= 128; ++v) expected.push_back(v);
    for (uint32_t v = 145; v <= 152; ++v) expected.push_back(v);
    for (uint32_t v = 241; v <= 256; ++v) expected.push_back(v);
    if (traps != expected) fail("ROCm #18829 deadlock band mismatch");

    /* LDS masking: at 26,112 B LDS, 128 VGPR is capped to 5 WGs/WGP by LDS so granule-8
     * over-prediction is masked, while 152 VGPR still traps (bug8=5 vs ceil24=4). */
    if (hm::is_rocm_18829_trap(128, 26112, 256) || !hm::is_rocm_18829_trap(152, 26112, 256))
        fail("LDS masking of #18829");
    if (hm::max_cooperative_blocks(152, 26112, 256, 20) != 80u)
        fail("152-VGPR cooperative clamp");
}

static void check_super_kernel_phases() {
    for (const auto &phase : hm::kSuperKernelPhases) {
        if (!phase.name || phase.alloc_vgpr() != phase.max_vgpr || !phase.safe_from_18829())
            fail("super-kernel phase violated ceil24 / #18829 safety");
        if (phase.max_lds_bytes > hm::kLdsPerWgMaxBytes || phase.resident_wgs_per_wgp() == 0u)
            fail("super-kernel phase exceeded LDS or zero occupancy");
        if (phase.max_grid(20u) != 20u * phase.resident_wgs_per_wgp())
            fail("super-kernel cooperative grid scaling");
    }
    /* Phase 4 persistent MoE work-stealer: 120 VGPR, 21760 B LDS, 6 WGs/WGP -> 120 blocks on 20 WGPs. */
    if (hm::kSuperKernelPhases[3].max_grid(20u) != 120u || !hm::kSuperKernelPhases[3].cooperative)
        fail("Phase 4 persistent MoE grid budget");
}

static void check_selection_and_moe_clamps() {
    /* selection_grid clamps tightly to ceil24 VGPR + LDS budget without over-subscribing. */
    for (uint32_t wgps : {10u, 20u, 32u}) {
        for (uint32_t vgpr : {96u, 120u, 152u, 168u, 192u}) {
            for (uint32_t lds : {0u, 8232u, 26112u, 32768u, 65536u}) {
                const uint32_t max_b = hm::max_cooperative_blocks(vgpr, lds, 256u, wgps);
                for (uint32_t m : {1u, 2u, 4u, 8u}) {
                    auto g = hm::selection_grid(m, 131072u, wgps, vgpr, lds);
                    if (g.tokens > 1u && uint64_t(g.tokens + g.blocks) * m > max_b)
                        fail("selection_grid exceeded ceil24 cooperative ceiling");
                }
            }
        }
    }

    /* hm_moe_persistent (cooperative) must fail closed above ceil24 residency (180 on 20 WGPs)
     * before calling hipLaunchCooperativeKernel, even with no GPU present. */
    alignas(16) hm_bf16 x[32]{};
    alignas(16) hm_expert ex[7]{};
    alignas(16) uint32_t ids[6]{0, 1, 2, 3, 4, 5};
    alignas(16) float routes[6]{1, 1, 1, 1, 1, 1};
    alignas(16) uint8_t groups[1024]{};
    alignas(16) float y[32]{};
    alignas(4) uint32_t err = 0;
    hm_context ctx{nullptr, &err};
    hm_moe p{x, ex, ids, routes, groups, y, 1, 32, 32, 6, 1000};
    const uint32_t max_moe =
        hm::max_cooperative_blocks(hm::kMoePersistentVgpr, hm::kMoePersistentLds, 128u, 20u);
    if (max_moe != 180u) fail("hm_moe_persistent max_coop expectation");
    if (hm_moe_persistent(ctx, p, max_moe + 1u) != HM_INVALID_ARGUMENT)
        fail("hm_moe_persistent did not reject over-subscribed cooperative grid");
    if (hm_moe_persistent(ctx, p, 65535u) != HM_INVALID_ARGUMENT)
        fail("hm_moe_persistent did not reject 65535 blocks");
}

int main() {
    check_ceil24_and_18829();
    check_super_kernel_phases();
    check_selection_and_moe_clamps();
    std::printf("test_occupancy: all checks passed\n");
    return 0;
}
