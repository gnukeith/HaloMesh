// Wave32 gfx1151 ISA audit target for HMZ3-v2 (version 3, 256-weight superblocks).
// Exercises both raw 256-weight superblock decode and fused M=1 GEMV (4-chain FMA +
// descending XOR sum_wave) using the multiply-free, zero-LUT helpers in zip3v2.hpp.
// Audited with both kernels/tests/audit_isa.py and strict Wave32/no-quarter-rate-mul checks.
#include "common.hpp"
#include "zip3v2.hpp"

__global__ __launch_bounds__(128) void zip3v2_wave32_decode_kernel(hm::hm_zip3_v2 w,
                                                                   uint32_t superblocks,
                                                                   hm_bf16 *out) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave_in_blk = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    const uint32_t super = blockIdx.x * (blockDim.x >> 5) + wave_in_blk;
    if (super >= superblocks) return;
    const uint32_t s = lane & 3u;
    const uint64_t block0 = uint64_t(super) << 3;
    const uint32_t *base_planes = w.planes + (block0 << 1) + block0;
    const uint8_t *base_sm = w.sign_mantissa + (block0 << 5);
    hm_bf16 *base_out = out + (block0 << 5);
    const uint32_t super_base = w.super_prefix[super];
    const uint32_t plane_idx = lane - (lane >> 2);
    const uint32_t word = s < 3u ? base_planes[plane_idx] : 0u;
    const uint32_t p0 = __builtin_amdgcn_update_dpp(0, word, 0x00, 15, 15, true);
    const uint32_t p1 = __builtin_amdgcn_update_dpp(0, word, 0x55, 15, 15, true);
    const uint32_t p2 = __builtin_amdgcn_update_dpp(0, word, 0xaa, 15, 15, true);
    const uint32_t cnt = uint32_t(__builtin_popcount(p0 & p1 & p2));
    const uint32_t bbase = hm::zip3v2_wave_block_base(super_base, cnt, lane);
    const hm::ZipBlock zb{p0, p1, p2, bbase};
    const uint32_t sm_off = lane << 3;
    uint32_t sm_lo, sm_hi;
    __builtin_memcpy(&sm_lo, base_sm + sm_off, 4);
    __builtin_memcpy(&sm_hi, base_sm + sm_off + 4u, 4);
    const auto strip = hm::unzip8_u32(w.exponents, w.first, zb, s << 3, sm_lo, sm_hi);
    __builtin_memcpy(base_out + sm_off, &strip, sizeof(strip));
}

__global__ __launch_bounds__(128) void zip3v2_wave32_gemv_m1_kernel(const hm_bf16 *x,
                                                                    hm::hm_zip3_v2 w, float *y,
                                                                    uint32_t n, uint32_t k,
                                                                    uint32_t *err) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave_in_blk = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    const uint32_t row = blockIdx.x * (blockDim.x >> 5) + wave_in_blk;
    if (row >= n) return;
    const uint64_t row_base = uint64_t(row) * uint64_t(k);
    const uint64_t row_blocks = row_base >> 5;
    const uint8_t *row_sm = w.sign_mantissa + row_base;
    const uint32_t *row_planes = w.planes + (row_blocks << 1) + row_blocks;
    const uint32_t *row_super = w.super_prefix + (row_base >> 8);
    const uint32_t s = lane & 3u;
    const uint32_t lane_plane = lane - (lane >> 2);
    float acc[4]{};
    for (uint32_t col = 0; col < k; col += 256u) {
        const uint32_t sm_off = col + (lane << 3);
        const uint32_t plane_idx = (col >> 4) + (col >> 5) + lane_plane;
        const uint64_t sm64 =
            __builtin_nontemporal_load(reinterpret_cast<const uint64_t *>(row_sm + sm_off));
        const uint32_t pw = s < 3u ? row_planes[plane_idx] : 0u;
        const uint32_t sb = row_super[col >> 8];
        const uint32_t p0 = __builtin_amdgcn_update_dpp(0, pw, 0x00, 15, 15, true);
        const uint32_t p1 = __builtin_amdgcn_update_dpp(0, pw, 0x55, 15, 15, true);
        const uint32_t p2 = __builtin_amdgcn_update_dpp(0, pw, 0xaa, 15, 15, true);
        const uint32_t cnt = uint32_t(__builtin_popcount(p0 & p1 & p2));
        const hm::ZipBlock zb{p0, p1, p2, hm::zip3v2_wave_block_base(sb, cnt, lane)};
        const auto v = hm::unzip8_u32(w.exponents, w.first, zb, s << 3, uint32_t(sm64),
                                      uint32_t(sm64 >> 32));
        hm::ZipStrip a;
        __builtin_memcpy(&a, x + sm_off, sizeof(a));
        hm::dense_accumulate(acc, v, a);
    }
    const float sum = hm::sum_wave(hm::dense_sum(acc));
    if (!lane) hm::store(y, HM_FP32, row, sum, err);
}
