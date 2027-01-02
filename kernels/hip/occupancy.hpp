#pragma once

/* Exact RDNA 3 / 3.5 (gfx11xx) Wave32 ceil24 VGPR + LDS occupancy model,
 * cooperative grid clamp (ROCm #18829 defense), and the four VGPR-bounded
 * super-kernel phase specifications with static 2-queue ACE affinity.
 *
 * Host+device constexpr header with zero runtime HIP occupancy queries:
 * never depends on hipOccupancyMaxActiveBlocksPerMultiprocessor (which uses
 * granule 8 instead of 24 on gfx1151 and over-predicts active WGs/WGP in
 * VGPR bands 97..104, 121..128, 145..152, and 241..256 for 256-thread blocks).
 */

#include <cstdint>

namespace hm {

inline constexpr uint32_t kWaveSize = 32u;
inline constexpr uint32_t kSimdsPerWgp = 4u;
inline constexpr uint32_t kVgprsPerSimd = 1536u;
inline constexpr uint32_t kVgprGranule = 24u;
inline constexpr uint32_t kMaxWavesPerSimd = 16u;
inline constexpr uint32_t kLdsPerWgpBytes = 128u * 1024u;
inline constexpr uint32_t kLdsPerWgMaxBytes = 64u * 1024u;
inline constexpr uint32_t kMaxWgsPerWgp = 32u;

/* Post-link gfx1151 metadata bounds for existing cooperative kernels
 * (verified by llvm-readelf -n on Release objects). */
inline constexpr uint32_t kSelectLocalCoopVgpr = 168u; /* measured 155 -> ceil24 = 168 */
inline constexpr uint32_t kSelectLocalCoopLds = 8232u;
inline constexpr uint32_t kMoePersistentVgpr = 168u;   /* measured 167 -> ceil24 = 168 */
inline constexpr uint32_t kMoePersistentLds = 128u;

constexpr uint32_t ceil_granule(uint32_t value, uint32_t granule) {
    return (value == 0u || granule == 0u) ? 0u : ((value + granule - 1u) / granule) * granule;
}

constexpr uint32_t ceil24(uint32_t vgprs) {
    return ceil_granule(vgprs, kVgprGranule);
}

constexpr uint32_t ceil8_buggy(uint32_t vgprs) {
    return ceil_granule(vgprs, 8u);
}

constexpr uint32_t waves_per_simd_for_granule(uint32_t vgprs, uint32_t granule) {
    const uint32_t alloc = ceil_granule(vgprs, granule);
    if (alloc == 0u) return kMaxWavesPerSimd;
    const uint32_t w = kVgprsPerSimd / alloc;
    return w < kMaxWavesPerSimd ? w : kMaxWavesPerSimd;
}

constexpr uint32_t waves_per_simd(uint32_t vgprs) {
    return waves_per_simd_for_granule(vgprs, kVgprGranule);
}

constexpr uint32_t wgs_per_wgp_lds(uint32_t lds_bytes) {
    if (lds_bytes == 0u) return kMaxWgsPerWgp;
    if (lds_bytes > kLdsPerWgMaxBytes) return 0u;
    const uint32_t by_lds = kLdsPerWgpBytes / lds_bytes;
    return by_lds < kMaxWgsPerWgp ? by_lds : kMaxWgsPerWgp;
}

constexpr uint32_t wgs_per_wgp_for_granule(uint32_t vgprs, uint32_t lds_bytes, uint32_t threads,
                                           uint32_t granule) {
    if (threads == 0u || (threads % kWaveSize) != 0u || threads > 1024u) return 0u;
    const uint32_t waves_per_wg = threads / kWaveSize;
    const uint32_t by_vgpr = (kSimdsPerWgp * waves_per_simd_for_granule(vgprs, granule)) /
                             waves_per_wg;
    const uint32_t by_lds = wgs_per_wgp_lds(lds_bytes);
    uint32_t bound = by_vgpr < by_lds ? by_vgpr : by_lds;
    return bound < kMaxWgsPerWgp ? bound : kMaxWgsPerWgp;
}

constexpr uint32_t wgs_per_wgp(uint32_t vgprs, uint32_t lds_bytes, uint32_t threads) {
    return wgs_per_wgp_for_granule(vgprs, lds_bytes, threads, kVgprGranule);
}

constexpr uint32_t max_cooperative_blocks(uint32_t vgprs, uint32_t lds_bytes, uint32_t threads,
                                          uint32_t wgps) {
    return wgps * wgs_per_wgp(vgprs, lds_bytes, threads);
}

constexpr uint32_t buggy_granule8_wgs_per_wgp(uint32_t vgprs, uint32_t lds_bytes,
                                              uint32_t threads) {
    return wgs_per_wgp_for_granule(vgprs, lds_bytes, threads, 8u);
}

/* True when ROCm #18829 (granule-8 occupancy query) predicts strictly more
 * concurrent workgroups per WGP than gfx11 hardware can co-reside under ceil24. */
constexpr bool is_rocm_18829_trap(uint32_t vgprs, uint32_t lds_bytes, uint32_t threads) {
    return buggy_granule8_wgs_per_wgp(vgprs, lds_bytes, threads) >
           wgs_per_wgp(vgprs, lds_bytes, threads);
}

/* Static 2-queue ACE assignment (never re-created or re-prioritized per step). */
enum class AqlQueueAffinity : uint8_t {
    MainNormal = 0, /* Persistent Q_main at HSA_AMD_QUEUE_PRIORITY_NORMAL */
    SideHigh = 1,   /* Persistent Q_side at HSA_AMD_QUEUE_PRIORITY_HIGH */
};

/* Four VGPR-bounded super-kernel phase budgets for gfx11xx decode/verify.
 * Each phase is pinned to a ceil24-clean boundary outside every #18829 band so
 * cooperative and persistent grids never deadlock and LDS never clips occupancy. */
enum class SuperKernelPhaseId : uint8_t {
    AttnPre = 0,
    AttnCoreWo = 1,
    FfnPreRouter = 2,
    PersistentWorkStealMoE = 3,
};

struct SuperKernelPhaseSpec {
    SuperKernelPhaseId id;
    const char *name;
    uint32_t max_vgpr;
    uint32_t max_lds_bytes;
    uint32_t threads;
    bool cooperative;
    AqlQueueAffinity queue;

    constexpr uint32_t alloc_vgpr() const { return ceil24(max_vgpr); }
    constexpr uint32_t resident_wgs_per_wgp() const {
        return wgs_per_wgp(max_vgpr, max_lds_bytes, threads);
    }
    constexpr uint32_t max_grid(uint32_t wgps) const {
        return max_cooperative_blocks(max_vgpr, max_lds_bytes, threads, wgps);
    }
    constexpr bool safe_from_18829() const {
        return !is_rocm_18829_trap(max_vgpr, max_lds_bytes, threads);
    }
};

inline constexpr SuperKernelPhaseSpec kSuperKernelPhases[4] = {
    {SuperKernelPhaseId::AttnPre, "Phase1_AttnPre", 96u, 16384u, 256u, false,
     AqlQueueAffinity::MainNormal},
    {SuperKernelPhaseId::AttnCoreWo, "Phase2_AttnCoreWo", 120u, 21760u, 256u, false,
     AqlQueueAffinity::MainNormal},
    {SuperKernelPhaseId::FfnPreRouter, "Phase3_FfnPreRouter", 96u, 16384u, 256u, false,
     AqlQueueAffinity::MainNormal},
    {SuperKernelPhaseId::PersistentWorkStealMoE, "Phase4_PersistentWorkStealMoE", 120u, 21760u,
     256u, true, AqlQueueAffinity::MainNormal},
};

/* Compile-time verification of all four phase budgets against ceil24 and #18829. */
static_assert(kSuperKernelPhases[0].alloc_vgpr() == 96u &&
              kSuperKernelPhases[0].resident_wgs_per_wgp() == 8u &&
              kSuperKernelPhases[0].safe_from_18829());
static_assert(kSuperKernelPhases[1].alloc_vgpr() == 120u &&
              kSuperKernelPhases[1].resident_wgs_per_wgp() == 6u &&
              kSuperKernelPhases[1].safe_from_18829());
static_assert(kSuperKernelPhases[2].alloc_vgpr() == 96u &&
              kSuperKernelPhases[2].resident_wgs_per_wgp() == 8u &&
              kSuperKernelPhases[2].safe_from_18829());
static_assert(kSuperKernelPhases[3].alloc_vgpr() == 120u &&
              kSuperKernelPhases[3].resident_wgs_per_wgp() == 6u &&
              kSuperKernelPhases[3].safe_from_18829());
static_assert(wgs_per_wgp(kSelectLocalCoopVgpr, kSelectLocalCoopLds, 256u) == 4u);
static_assert(wgs_per_wgp(kMoePersistentVgpr, kMoePersistentLds, 128u) == 9u);

} // namespace hm
