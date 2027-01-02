// Relu2 MXFP4 W2 v4 kernels for gfx1151 (RDNA 3.5, wave32).
//
// One CTA is 256 threads = 8 waves. There are 16 output-row tiles
// (kTileRows = 128 rows; lane l owns rows 4*l .. 4*l+3). A wave processes two
// neuron pairs (j, j+16), j in 0..15; dense uses pairs (w, w+8), gated uses the
// packer/builder's balanced pair order order[z][w*2+q]. For each pair the two
// per-neuron FMA chains are evaluated in ascending g order, combined as
// a_j = chain_j + chain_{j+16} (tree step 16), written to shared memory, and
// after __syncthreads reduced over j = 0..15 with steps 8,4,2,1. That is the
// exact tree_reduce32 order of relu2_w2_v4_spec.hpp. Shared memory is exactly
// 2 tokens * 16 pairs * 128 rows * 4 B = 16 KiB so four 8-wave CTAs fit per
// CU (32 waves/CU == 16 waves/SIMD).
//
// Weight decode has two paths chosen once per CTA from the packer's
// expert_flags byte (bit 0: every scale of the expert is in [1, 252]):
// * fast path: 64-byte E2M1 table in global/L1 * 2^(sc-127) with strict IEEE
//   multiply (denorm mode 3), no per-group scale-word branch. The dense C=1
//   path (most rows) hoists tile/neuron/row bases to scalar registers with
//   w4_uniform_u32 so global loads use an SGPR base plus 32-bit VGPR offsets
//   and prefetches three groups. Other fast paths prefetch two groups.
// * checked path: every weight is decoded with w4_weight_bits (bit-identical
//   to weight_from_panel for all 4096 scale/nibble pairs, including scales
//   0/253/254/255 and subnormals) and tokens are processed one pass at a time.
// C == 2 fast entries decode each weight once and feed both tokens; C == 3/4
// entries loop one token per pass. The checked path always uses one-token
// passes. Every skipped group is protected by the packer's force masks and
// per-neuron safe_min_exp escalation, so dense and gated results and error
// bits are bit-identical to the canonical reference.
//
// Mock host-syntax check (no hipcc/GPU):
// clang++ -x c++ -std=c++20 -fsyntax-only -D__HIPCC__ -Imock_hip -I. \
// -Wall -Wextra -Wpedantic -Wshadow -Werror relu2_w2_v4_gfx1151.hip
// Cross-build on the dev build host (never on a compute node):
// hipcc -O3 -DNDEBUG -std=c++20 -Wall -Wextra -Werror -ffp-contract=off \
// -fno-fast-math -fno-gpu-flush-denormals-to-zero \
// -Xclang -fdenormal-fp-math-f32=ieee -mno-wavefrontsize64 \
// --offload-arch=gfx1151 -I. -c relu2_w2_v4_gfx1151.hip

#include <hip/hip_runtime.h>

#include "relu2_w2_v4_spec.hpp"

namespace relu2w2 {

#if defined(__HIP_DEVICE_COMPILE__)
static_assert(kLanes == 32u, "wave32 required");
static_assert(kRowsPerLane == 4u, "4 rows per lane");
static_assert(kTileRows == 128u, "128-row tile");
static_assert(kBlockWaves == 8u && kBlockThreads == 256u, "8 waves per CTA");
static_assert(kNeuronPairs == 16u && kPairsPerWave == 2u, "16 pair tasks");
static_assert(kMaxN <= 65536u, "for N*K/2 byte offsets in uint32");
#if defined(__AMDGCN_WAVEFRONT_SIZE__) && (__AMDGCN_WAVEFRONT_SIZE__ != 32u)
#error "relu2_w2_v4 kernels require wave32"
#endif
#endif

__device__ __forceinline__ bool wave32_ok_dev() {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    return __builtin_amdgcn_wavefrontsize() == 32;
#else
    return true;
#endif
}

__device__ __forceinline__ void flag_error_dev(uint32_t* err_flag, uint32_t bits) {
    if (err_flag != nullptr && is_ptr_aligned(err_flag, 4u) && bits != kErrNone)
        (void)atomicOr(err_flag, bits);
}

__device__ __forceinline__ uint32_t w4_shfl_xor_u32(uint32_t v, uint32_t offset) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __shfl_xor(v, int(offset), 32);
#else
    (void)offset;
    return v;
#endif
}

// Move a wave-uniform value into the scalar register file so address arithmetic
// runs on the SALU and global loads use an SGPR base plus 32-bit VGPR offset.
__device__ __forceinline__ uint32_t w4_uniform_u32(uint32_t v) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__)
    return __builtin_amdgcn_readfirstlane(v);
#else
    return v;
#endif
}

// Bitonic sort across one wave: descending key, ascending id on ties.
// Lanes 0..15 carry the real pair tasks (key = pair work); lanes 16..31 carry
// (key=0, id=lane) sentinels so real tasks sort ahead even when their work is 0.
__device__ __forceinline__ void w4_bitonic_sort32(uint32_t& key, uint32_t& id) {
    const uint32_t lane = threadIdx.x & 31u;
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
    for (uint32_t k = 2u; k <= 32u; k <<= 1u) {
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
        for (uint32_t j = k >> 1u; j > 0u; j >>= 1u) {
            const uint32_t ok = w4_shfl_xor_u32(key, j);
            const uint32_t oi = w4_shfl_xor_u32(id, j);
            const bool desc = ((lane & k) == 0u);
            const bool lower = ((lane & j) == 0u);
            const bool a_before_b = (key > ok) || (key == ok && id < oi);
            const bool keep = (lower == desc) ? a_before_b : !a_before_b;
            key = keep ? key : ok;
            id = keep ? id : oi;
        }
    }
}

__device__ __forceinline__ void w4_classify_input(float x, uint32_t safe_field,
                                                  uint32_t bit, uint32_t& in_mask,
                                                  uint32_t& unsafe_mask) {
    const uint32_t bits = f32_to_bits(x);
    if (is_zero_bits(bits)) return;
    in_mask |= bit;
    const uint32_t ef = (bits >> 23u) & 0xFFu;
    if (ef == 0u || ef == 255u || ef < safe_field) unsafe_mask |= bit;
}

__device__ __forceinline__ float w4_load_x_checked(const float* __restrict__ p,
                                                   uint32_t& local_err) {
    const float x = *p;
    if (is_nonfinite_bits(f32_to_bits(x))) local_err |= kErrNonFiniteInput;
    return x;
}

template <uint32_t CT>
__device__ __forceinline__ void w4_apply_fast(float (&acc)[CT][4],
                                              const float* __restrict__ lut,
                                              uint32_t nw, uint32_t sw,
                                              const float (&x)[CT]) {
    const uint32_t n0 = nw & 0xFu;
    const uint32_t n1 = (nw >> 4u) & 0xFu;
    const uint32_t n2 = (nw >> 8u) & 0xFu;
    const uint32_t n3 = (nw >> 12u) & 0xFu;
    const float s0 = bits_to_f32((sw << 23u) & 0x7F800000u);
    const float s1 = bits_to_f32((sw << 15u) & 0x7F800000u);
    const float s2 = bits_to_f32((sw << 7u) & 0x7F800000u);
    const float s3 = bits_to_f32((sw >> 1u) & 0x7F800000u);
    const float w0 = w4_mul(lut[n0], s0);
    const float w1 = w4_mul(lut[n1], s1);
    const float w2 = w4_mul(lut[n2], s2);
    const float w3 = w4_mul(lut[n3], s3);
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
    for (uint32_t t = 0u; t < CT; ++t) {
        acc[t][0] = w4_fma(w0, x[t], acc[t][0]);
        acc[t][1] = w4_fma(w1, x[t], acc[t][1]);
        acc[t][2] = w4_fma(w2, x[t], acc[t][2]);
        acc[t][3] = w4_fma(w3, x[t], acc[t][3]);
    }
}

template <uint32_t R, uint32_t CT>
__device__ __forceinline__ void w4_apply_slow_row(float (&acc)[CT][4],
                                                  uint32_t nib, uint32_t sc,
                                                  const float (&x)[CT],
                                                  uint32_t& local_err) {
    const float w = bits_to_f32(w4_weight_bits(nib, sc, local_err));
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
    for (uint32_t t = 0u; t < CT; ++t)
        acc[t][R] = w4_fma(w, x[t], acc[t][R]);
}

template <uint32_t CT>
__device__ __forceinline__ void w4_apply_slow(float (&acc)[CT][4], uint32_t nw,
                                              uint32_t sw, const float (&x)[CT],
                                              uint32_t& local_err) {
    w4_apply_slow_row<0u, CT>(acc, nw & 0xFu, sw & 0xFFu, x, local_err);
    w4_apply_slow_row<1u, CT>(acc, (nw >> 4u) & 0xFu, (sw >> 8u) & 0xFFu, x,
                              local_err);
    w4_apply_slow_row<2u, CT>(acc, (nw >> 8u) & 0xFu, (sw >> 16u) & 0xFFu, x,
                              local_err);
    w4_apply_slow_row<3u, CT>(acc, (nw >> 12u) & 0xFu, sw >> 24u, x, local_err);
}

// Compute one neuron chain over g ascending and return its 4 row partials.
// kFast selects the scale-normal fast path; kGated selects the compacted
// active-group list for `neuron`.
template <uint32_t CT, bool kGated, bool kFast>
__device__ __forceinline__ void w4_chain(
    float (&acc)[CT][4], const uint8_t* __restrict__ nibbles,
    const uint8_t* __restrict__ scales, const float* __restrict__ mid,
    const uint32_t (&out_idx)[CT], uint32_t N, uint32_t K, uint32_t tile,
    uint32_t neuron, uint32_t lane, uint32_t eid,
    const uint16_t* __restrict__ counts_z,
    const uint8_t* __restrict__ glists_z, const float* __restrict__ lut,
    uint32_t& local_err) {
    (void)counts_z;
    (void)glists_z;
    (void)lut;
    const uint32_t G = K >> 5u;
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
    for (uint32_t t = 0u; t < CT; ++t)
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
        for (uint32_t r = 0u; r < 4u; ++r) acc[t][r] = 0.0f;

    if constexpr (!kGated && kFast && CT == 1u) {
        // Dense C=1 fast path: scalar bases + 32-bit VGPR lane offsets.
        const uint32_t tile_u = w4_uniform_u32(tile);
        const uint32_t neuron_u = w4_uniform_u32(neuron);
        const uint32_t eid_u = w4_uniform_u32(eid);
        const uint32_t row_u = w4_uniform_u32(out_idx[0]);
        const uint8_t* nib_e =
            nibbles + size_t(eid_u) * size_t(v4_nibble_bytes(N, K));
        const uint8_t* sc_e =
            scales + size_t(eid_u) * size_t(v4_scale_bytes(N, K));
        const uint8_t* nib_base =
            nib_e + (size_t(tile_u) * 32u + size_t(neuron_u)) * kTileChunkBytes;
        const uint8_t* sc_base = sc_e + size_t(tile_u) * kTileRows;
        const float* xp = mid + size_t(row_u) * size_t(K) + size_t(neuron_u);
        uint32_t nib_off = lane * 2u;
        uint32_t sc_off = lane * kRowsPerLane;
        const uint32_t nib_stride = N * 16u;
        uint32_t xoff = 0u;
        constexpr uint32_t kDepth = 3u;
        uint32_t g = 0u;
        while (g + kDepth <= G) {
            uint32_t nw[kDepth];
            uint32_t sw[kDepth];
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
            for (uint32_t k = 0u; k < kDepth; ++k) {
                nw[k] = uint32_t(*reinterpret_cast<const uint16_t*>(
                    nib_base + nib_off));
                sw[k] = *reinterpret_cast<const uint32_t*>(sc_base + sc_off);
                nib_off += nib_stride;
                sc_off += N;
            }
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
            for (uint32_t k = 0u; k < kDepth; ++k) {
                float xv[1];
                xv[0] = w4_load_x_checked(xp + xoff, local_err);
                xoff += 32u;
                w4_apply_fast<1u>(acc, lut, nw[k], sw[k], xv);
            }
            g += kDepth;
        }
        while (g < G) {
            const uint32_t nw = uint32_t(
                *reinterpret_cast<const uint16_t*>(nib_base + nib_off));
            const uint32_t sw =
                *reinterpret_cast<const uint32_t*>(sc_base + sc_off);
            float xv[1];
            xv[0] = w4_load_x_checked(xp + xoff, local_err);
            w4_apply_fast<1u>(acc, lut, nw, sw, xv);
            nib_off += nib_stride;
            sc_off += N;
            xoff += 32u;
            ++g;
        }
    } else if constexpr (!kGated && kFast && CT == 2u) {
        // Dense C=2 fast path: SGPR weight bases and 32-bit VGPR offsets,
        // VGPR x pointers (one weight decode feeds both tokens).
        const uint32_t tile_u = w4_uniform_u32(tile);
        const uint32_t neuron_u = w4_uniform_u32(neuron);
        const uint32_t eid_u = w4_uniform_u32(eid);
        const uint8_t* nib_e =
            nibbles + size_t(eid_u) * size_t(v4_nibble_bytes(N, K));
        const uint8_t* sc_e =
            scales + size_t(eid_u) * size_t(v4_scale_bytes(N, K));
        const uint8_t* nib_base =
            nib_e + (size_t(tile_u) * 32u + size_t(neuron_u)) * kTileChunkBytes;
        const uint8_t* sc_base = sc_e + size_t(tile_u) * kTileRows;
        const float* xp0 = mid + size_t(out_idx[0]) * size_t(K) + size_t(neuron);
        const float* xp1 = mid + size_t(out_idx[1]) * size_t(K) + size_t(neuron);
        uint32_t nib_off = lane * 2u;
        uint32_t sc_off = lane * kRowsPerLane;
        const uint32_t nib_stride = N * 16u;
        constexpr uint32_t kDepth = 2u;
        uint32_t g = 0u;
        while (g + kDepth <= G) {
            uint32_t nw[kDepth];
            uint32_t sw[kDepth];
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
            for (uint32_t k = 0u; k < kDepth; ++k) {
                nw[k] = uint32_t(*reinterpret_cast<const uint16_t*>(
                    nib_base + nib_off));
                sw[k] = *reinterpret_cast<const uint32_t*>(sc_base + sc_off);
                nib_off += nib_stride;
                sc_off += N;
            }
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
            for (uint32_t k = 0u; k < kDepth; ++k) {
                float xv[2];
                xv[0] = w4_load_x_checked(xp0, local_err);
                xv[1] = w4_load_x_checked(xp1, local_err);
                xp0 += 32u;
                xp1 += 32u;
                w4_apply_fast<2u>(acc, lut, nw[k], sw[k], xv);
            }
            g += kDepth;
        }
        while (g < G) {
            const uint32_t nw = uint32_t(
                *reinterpret_cast<const uint16_t*>(nib_base + nib_off));
            const uint32_t sw =
                *reinterpret_cast<const uint32_t*>(sc_base + sc_off);
            float xv[2];
            xv[0] = w4_load_x_checked(xp0, local_err);
            xv[1] = w4_load_x_checked(xp1, local_err);
            xp0 += 32u;
            xp1 += 32u;
            w4_apply_fast<2u>(acc, lut, nw, sw, xv);
            nib_off += nib_stride;
            sc_off += N;
            ++g;
        }
    } else if constexpr (!kGated) {
        // Dense C=2 fast path and dense checked path (pointer-per-lane style).
        const size_t nib_base =
            (size_t(tile) * 32u + size_t(neuron)) * kTileChunkBytes +
            size_t(lane) * 2u;
        const size_t sc_base =
            size_t(tile) * kTileRows + size_t(lane) * kRowsPerLane;
        const size_t nib_stride = size_t(N) * 16u;
        const uint8_t* nib_e =
            nibbles + size_t(eid) * size_t(v4_nibble_bytes(N, K));
        const uint8_t* sc_e =
            scales + size_t(eid) * size_t(v4_scale_bytes(N, K));
        const uint8_t* np = nib_e + nib_base;
        const uint8_t* sp = sc_e + sc_base;
        const float* xp[CT];
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
        for (uint32_t t = 0u; t < CT; ++t)
            xp[t] = mid + size_t(out_idx[t]) * size_t(K) + size_t(neuron);
        if constexpr (kFast) {
            constexpr uint32_t kDepth = 2u;
            uint32_t g = 0u;
            while (g + kDepth <= G) {
                uint32_t nw[kDepth];
                uint32_t sw[kDepth];
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
                for (uint32_t k = 0u; k < kDepth; ++k) {
                    nw[k] = uint32_t(*reinterpret_cast<const uint16_t*>(np));
                    sw[k] = *reinterpret_cast<const uint32_t*>(sp);
                    np += nib_stride;
                    sp += N;
                }
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
                for (uint32_t k = 0u; k < kDepth; ++k) {
                    float xv[CT];
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
                    for (uint32_t t = 0u; t < CT; ++t) {
                        xv[t] = w4_load_x_checked(xp[t], local_err);
                        xp[t] += 32u;
                    }
                    w4_apply_fast<CT>(acc, lut, nw[k], sw[k], xv);
                }
                g += kDepth;
            }
            while (g < G) {
                const uint32_t nw =
                    uint32_t(*reinterpret_cast<const uint16_t*>(np));
                const uint32_t sw = *reinterpret_cast<const uint32_t*>(sp);
                float xv[CT];
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
                for (uint32_t t = 0u; t < CT; ++t) {
                    xv[t] = w4_load_x_checked(xp[t], local_err);
                    xp[t] += 32u;
                }
                w4_apply_fast<CT>(acc, lut, nw, sw, xv);
                np += nib_stride;
                sp += N;
                ++g;
            }
        } else {
            for (uint32_t g = 0u; g < G; ++g) {
                const uint32_t nw =
                    uint32_t(*reinterpret_cast<const uint16_t*>(np));
                const uint32_t sw = *reinterpret_cast<const uint32_t*>(sp);
                float xv[CT];
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
                for (uint32_t t = 0u; t < CT; ++t) {
                    xv[t] = w4_load_x_checked(xp[t], local_err);
                    xp[t] += 32u;
                }
                w4_apply_slow<CT>(acc, nw, sw, xv, local_err);
                np += nib_stride;
                sp += N;
            }
        }
    } else {
        // Gated path (fast and checked): compacted active-group list.
        const uint32_t cnt = uint32_t(counts_z[neuron]);
        const uint8_t* list = glists_z + size_t(neuron) * size_t(G);
        const size_t nib_base =
            (size_t(tile) * 32u + size_t(neuron)) * kTileChunkBytes +
            size_t(lane) * 2u;
        const size_t sc_base =
            size_t(tile) * kTileRows + size_t(lane) * kRowsPerLane;
        const uint8_t* nib_e =
            nibbles + size_t(eid) * size_t(v4_nibble_bytes(N, K));
        const uint8_t* sc_e =
            scales + size_t(eid) * size_t(v4_scale_bytes(N, K));
        const uint8_t* nib_lane = nib_e + nib_base;
        const uint8_t* sc_lane = sc_e + sc_base;
        const float* xbase[CT];
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
        for (uint32_t t = 0u; t < CT; ++t)
            xbase[t] = mid + size_t(out_idx[t]) * size_t(K) + size_t(neuron);
        uint32_t i = 0u;
        if constexpr (kFast) {
            constexpr uint32_t kDepth = (CT == 1u) ? 3u : 2u;
            while (i + kDepth <= cnt) {
                uint32_t gs[kDepth];
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
                for (uint32_t k = 0u; k < kDepth; ++k)
                    gs[k] = uint32_t(list[i + k]);
                uint32_t nw[kDepth];
                uint32_t sw[kDepth];
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
                for (uint32_t k = 0u; k < kDepth; ++k) {
                    const uint32_t g = gs[k];
                    const uint32_t goff = g * N;
                    nw[k] = uint32_t(*reinterpret_cast<const uint16_t*>(
                        nib_lane + (goff << 4u)));
                    sw[k] = *reinterpret_cast<const uint32_t*>(sc_lane + goff);
                }
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
                for (uint32_t k = 0u; k < kDepth; ++k) {
                    float xv[CT];
                    const uint32_t kcol = gs[k] << 5u;
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
                    for (uint32_t t = 0u; t < CT; ++t)
                        xv[t] = w4_load_x_checked(xbase[t] + kcol, local_err);
                    w4_apply_fast<CT>(acc, lut, nw[k], sw[k], xv);
                }
                i += kDepth;
            }
            while (i < cnt) {
                const uint32_t g = uint32_t(list[i]);
                const uint32_t goff = g * N;
                const uint32_t kcol = g << 5u;
                const uint32_t nw = uint32_t(*reinterpret_cast<const uint16_t*>(
                    nib_lane + (goff << 4u)));
                const uint32_t sw =
                    *reinterpret_cast<const uint32_t*>(sc_lane + goff);
                float xv[CT];
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
                for (uint32_t t = 0u; t < CT; ++t)
                    xv[t] = w4_load_x_checked(xbase[t] + kcol, local_err);
                w4_apply_fast<CT>(acc, lut, nw, sw, xv);
                ++i;
            }
        } else {
            while (i < cnt) {
                const uint32_t g = uint32_t(list[i]);
                const uint32_t goff = g * N;
                const uint32_t kcol = g << 5u;
                const uint32_t nw = uint32_t(*reinterpret_cast<const uint16_t*>(
                    nib_lane + (goff << 4u)));
                const uint32_t sw =
                    *reinterpret_cast<const uint32_t*>(sc_lane + goff);
                float xv[CT];
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
                for (uint32_t t = 0u; t < CT; ++t)
                    xv[t] = w4_load_x_checked(xbase[t] + kcol, local_err);
                w4_apply_slow<CT>(acc, nw, sw, xv, local_err);
                ++i;
            }
        }
    }
}

template <uint32_t CT, bool kGated, bool kFast>
__device__ __forceinline__ void w4_process_pass(
    const float* __restrict__ mid, const uint8_t* __restrict__ nibbles,
    const uint8_t* __restrict__ scales, const float* __restrict__ lut,
    const uint32_t (&out_idx)[CT], const uint16_t* __restrict__ counts_z,
    const uint8_t* __restrict__ glists_z, const uint8_t* __restrict__ order_z,
    float* __restrict__ s_a, float* __restrict__ slot_partial, uint32_t N,
    uint32_t K, uint32_t tile, uint32_t eid, uint32_t& local_err) {
    (void)counts_z;
    (void)glists_z;
    (void)order_z;
    (void)lut;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll 1
#endif
    for (uint32_t q = 0u; q < kPairsPerWave; ++q) {
        uint32_t pair;
        if constexpr (kGated) {
            pair = uint32_t(order_z[wave * kPairsPerWave + q]);
        } else {
            pair = wave + ((q == 0u) ? 0u : 8u);
        }
        float a[CT][4];
        float b[CT][4];
        w4_chain<CT, kGated, kFast>(a, nibbles, scales, mid, out_idx, N, K, tile,
                                    pair, lane, eid, counts_z, glists_z, lut,
                                    local_err);
        w4_chain<CT, kGated, kFast>(b, nibbles, scales, mid, out_idx, N, K, tile,
                                    pair + 16u, lane, eid, counts_z, glists_z,
                                    lut, local_err);
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
        for (uint32_t t = 0u; t < CT; ++t) {
            float4 v;
            v.x = w4_add(a[t][0], b[t][0]);
            v.y = w4_add(a[t][1], b[t][1]);
            v.z = w4_add(a[t][2], b[t][2]);
            v.w = w4_add(a[t][3], b[t][3]);
            float* dst = s_a + (size_t(t) * kNeuronPairs + pair) * kTileRows +
                         size_t(lane) * kRowsPerLane;
            *reinterpret_cast<float4*>(dst) = v;
        }
    }
    __syncthreads();
    if (tid < kTileRows) {
        const uint32_t row = tile * kTileRows + tid;
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
        for (uint32_t t = 0u; t < CT; ++t) {
            float av[kNeuronPairs];
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
            for (uint32_t j = 0u; j < kNeuronPairs; ++j)
                av[j] = s_a[(size_t(t) * kNeuronPairs + j) * kTileRows + tid];
            av[0] = w4_add(av[0], av[8]);
            av[1] = w4_add(av[1], av[9]);
            av[2] = w4_add(av[2], av[10]);
            av[3] = w4_add(av[3], av[11]);
            av[4] = w4_add(av[4], av[12]);
            av[5] = w4_add(av[5], av[13]);
            av[6] = w4_add(av[6], av[14]);
            av[7] = w4_add(av[7], av[15]);
            av[0] = w4_add(av[0], av[4]);
            av[1] = w4_add(av[1], av[5]);
            av[2] = w4_add(av[2], av[6]);
            av[3] = w4_add(av[3], av[7]);
            av[0] = w4_add(av[0], av[2]);
            av[1] = w4_add(av[1], av[3]);
            av[0] = w4_add(av[0], av[1]);
            const float total = av[0];
            if (!is_finite_f32(total)) local_err |= kErrNonFiniteCompute;
            slot_partial[size_t(out_idx[t]) * size_t(N) + row] = total;
        }
    }
}

template <bool kGated>
__device__ __forceinline__ void w4_kernel_body(
    const float* __restrict__ mid, const uint8_t* __restrict__ nibbles,
    const uint8_t* __restrict__ scales, const uint8_t* __restrict__ expert_flags,
    const float* __restrict__ e2m1_lut, const CompactRouteTable* __restrict__ route,
    const uint16_t* __restrict__ counts, const uint8_t* __restrict__ glists,
    const uint8_t* __restrict__ order, float* __restrict__ slot_partial,
    uint32_t* __restrict__ err_flag, float* s_a, uint32_t M, uint32_t N,
    uint32_t K, uint32_t top_k, uint32_t num_experts) {
    (void)counts;
    (void)glists;
    (void)order;
    const uint32_t tid = threadIdx.x;
    uint32_t local_err = kErrNone;
    const uint32_t dim_err = w4_dim_error(M, N, K, top_k, num_experts);
    const bool bad = kGated
                         ? w4_gated_bad_launch(
                               mid, nibbles, scales, expert_flags, e2m1_lut, route,
                               counts, glists, order, slot_partial, err_flag,
                               blockDim.x, blockDim.y, blockDim.z, gridDim.x,
                               gridDim.y, gridDim.z, N)
                         : w4_dense_bad_launch(
                               mid, nibbles, scales, expert_flags, e2m1_lut, route,
                               slot_partial, err_flag, blockDim.x, blockDim.y,
                               blockDim.z, gridDim.x, gridDim.y, gridDim.z, N);
    if (bad || dim_err != kErrNone) {
        if (blockIdx.x == 0u && blockIdx.y == 0u && blockIdx.z == 0u &&
            tid == 0u)
            flag_error_dev(err_flag, (bad ? kErrLaunchContract : 0u) | dim_err);
        return;
    }
    if (!wave32_ok_dev()) {
        if (blockIdx.x == 0u && blockIdx.y == 0u && blockIdx.z == 0u &&
            tid == 0u)
            flag_error_dev(err_flag, kErrLaunchContract);
        return;
    }
    const uint32_t tile = blockIdx.x;
    const uint32_t num_tiles = N / kTileRows;
    if (tile >= num_tiles) return;
    const uint32_t z = blockIdx.z;
    const CompactRouteEntry entry = route->entries[z];
    const uint32_t ent_err = route_entry_error(entry, M, top_k, num_experts);
    if (ent_err != kErrNone) {
        if (tid == 0u) flag_error_dev(err_flag, ent_err);
        return;
    }
    if (entry.expert_id == kNoExpert) return;
    uint32_t C, o0, o1, o2, o3;
    entry_active_rows(entry, top_k, C, o0, o1, o2, o3);
    const uint32_t eid = uint32_t(entry.expert_id);
    const uint32_t G = K >> 5u;
    const uint16_t* counts_z = nullptr;
    const uint8_t* glists_z = nullptr;
    const uint8_t* order_z = nullptr;
    if constexpr (kGated) {
        counts_z = counts + size_t(z) * 32u;
        glists_z = glists + size_t(z) * 32u * G;
        order_z = order + size_t(z) * 16u;
    }
    const bool all_normal = (expert_flags[eid] & 1u) != 0u;
    if (!all_normal) {
        for (uint32_t p = 0u; p < C; ++p) {
            uint32_t row_idx = o0;
            if (p == 1u)
                row_idx = o1;
            else if (p == 2u)
                row_idx = o2;
            else if (p == 3u)
                row_idx = o3;
            const uint32_t oi[1] = {row_idx};
            w4_process_pass<1u, kGated, false>(
                mid, nibbles, scales, e2m1_lut, oi, counts_z, glists_z, order_z,
                s_a, slot_partial, N, K, tile, eid, local_err);
            if (p + 1u < C) __syncthreads();
        }
        if (local_err != kErrNone) flag_error_dev(err_flag, local_err);
        return;
    }
    if (C == 2u) {
        const uint32_t oi[2] = {o0, o1};
        w4_process_pass<2u, kGated, true>(
            mid, nibbles, scales, e2m1_lut, oi, counts_z, glists_z, order_z, s_a,
            slot_partial, N, K, tile, eid, local_err);
    } else {
        for (uint32_t p = 0u; p < C; ++p) {
            uint32_t row_idx = o0;
            if (p == 1u)
                row_idx = o1;
            else if (p == 2u)
                row_idx = o2;
            else if (p == 3u)
                row_idx = o3;
            const uint32_t oi[1] = {row_idx};
            w4_process_pass<1u, kGated, true>(
                mid, nibbles, scales, e2m1_lut, oi, counts_z, glists_z, order_z,
                s_a, slot_partial, N, K, tile, eid, local_err);
            if (p + 1u < C) __syncthreads();
        }
    }
    if (local_err != kErrNone) flag_error_dev(err_flag, local_err);
}

__launch_bounds__(kBlockThreads)
__global__ void relu2_w2_v4_dense_kernel(
    const float* __restrict__ mid, const uint8_t* __restrict__ nibbles,
    const uint8_t* __restrict__ scales, const uint8_t* __restrict__ expert_flags,
    const float* __restrict__ e2m1_lut, const CompactRouteTable* __restrict__ route,
    float* __restrict__ slot_partial, uint32_t* __restrict__ err_flag, uint32_t M,
    uint32_t N, uint32_t K, uint32_t top_k, uint32_t num_experts) {
    __shared__ alignas(16) float s_a[2u * kNeuronPairs * kTileRows];
    w4_kernel_body<false>(mid, nibbles, scales, expert_flags, e2m1_lut, route,
                          nullptr, nullptr, nullptr, slot_partial, err_flag, s_a,
                          M, N, K, top_k, num_experts);
}

__launch_bounds__(kBlockThreads)
__global__ void relu2_w2_v4_gated_kernel(
    const float* __restrict__ mid, const uint8_t* __restrict__ nibbles,
    const uint8_t* __restrict__ scales, const uint8_t* __restrict__ expert_flags,
    const float* __restrict__ e2m1_lut, const CompactRouteTable* __restrict__ route,
    const uint16_t* __restrict__ counts, const uint8_t* __restrict__ glists,
    const uint8_t* __restrict__ order, float* __restrict__ slot_partial,
    uint32_t* __restrict__ err_flag, uint32_t M, uint32_t N, uint32_t K,
    uint32_t top_k, uint32_t num_experts) {
    __shared__ alignas(16) float s_a[2u * kNeuronPairs * kTileRows];
    w4_kernel_body<true>(mid, nibbles, scales, expert_flags, e2m1_lut, route,
                         counts, glists, order, slot_partial, err_flag, s_a, M, N,
                         K, top_k, num_experts);
}

__launch_bounds__(kBuildThreads)
__global__ void relu2_bitmask_build_v4_kernel(
    const float* __restrict__ mid, const uint32_t* __restrict__ force_masks,
    const uint8_t* __restrict__ safe_min_exp,
    const CompactRouteTable* __restrict__ route, uint32_t* __restrict__ masks,
    uint16_t* __restrict__ counts, uint8_t* __restrict__ glists,
    uint8_t* __restrict__ order, uint32_t* __restrict__ err_flag, uint32_t U,
    uint32_t M, uint32_t K, uint32_t top_k, uint32_t num_experts) {
    __shared__ uint32_t s_masks[kMaxBlocks];
    __shared__ uint32_t s_unsafe;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t z = blockIdx.x;
    const uint32_t dim_err = compact_dim_error(M, top_k, num_experts);
    const bool bad = w4_build_bad_launch(
        mid, force_masks, safe_min_exp, route, masks, counts, glists, order,
        err_flag, blockDim.x, blockDim.y, blockDim.z, gridDim.x, gridDim.y,
        gridDim.z, U);
    const bool shape_bad = K == 0u || (K % kMxfp4Block) != 0u ||
                           K > kMaxNeurons || U == 0u || U > kMaxCompactEntries;
    if (bad || dim_err != kErrNone || shape_bad) {
        if (blockIdx.x == 0u && blockIdx.y == 0u && blockIdx.z == 0u &&
            tid == 0u)
            flag_error_dev(err_flag,
                           (bad ? kErrLaunchContract : 0u) | dim_err |
                               (shape_bad ? kErrInvalidDim : 0u));
        return;
    }
    if (!wave32_ok_dev()) {
        if (blockIdx.x == 0u && blockIdx.y == 0u && blockIdx.z == 0u &&
            tid == 0u)
            flag_error_dev(err_flag, kErrLaunchContract);
        return;
    }
    if (z >= U) return;
    const uint32_t G = K >> 5u;
    const CompactRouteEntry entry = route->entries[z];
    const uint32_t ent_err = route_entry_error(entry, M, top_k, num_experts);
    if (ent_err != kErrNone) {
        if (tid == 0u) flag_error_dev(err_flag, ent_err);
        return;
    }
    const uint32_t eid = uint32_t(entry.expert_id);
    if (eid == kNoExpert) {
        for (uint32_t g = tid; g < G; g += kBuildThreads)
            masks[size_t(z) * G + g] = 0u;
        for (uint32_t j = tid; j < 32u; j += kBuildThreads)
            counts[size_t(z) * 32u + j] = 0u;
        for (size_t i = tid; i < size_t(32u) * G; i += kBuildThreads)
            glists[size_t(z) * 32u * G + i] = 0u;
        if (tid < 16u) order[size_t(z) * 16u + tid] = 0u;
        return;
    }
    uint32_t C, o0, o1, o2, o3;
    entry_active_rows(entry, top_k, C, o0, o1, o2, o3);
    const uint32_t rows[4] = {o0, o1, o2, o3};
    const uint32_t* force_e = force_masks + size_t(eid) * G;
    const uint8_t* safe_e = safe_min_exp + size_t(eid) * G * 32u;
    if (tid == 0u) s_unsafe = 0u;
    __syncthreads();
    const uint32_t iter_stride = kBuildWaves * kBuildGroupsPerWave;
    const uint32_t chunk = lane & 7u;
    const uint32_t group_slot = lane >> 3u;
    const uint32_t j0 = chunk * 4u;
    for (uint32_t base = 0u; base < G; base += iter_stride) {
        const uint32_t g = base + wave * kBuildGroupsPerWave + group_slot;
        if (g >= G) continue;
        const uint32_t s0 = uint32_t(safe_e[size_t(g) * 32u + j0 + 0u]);
        const uint32_t s1 = uint32_t(safe_e[size_t(g) * 32u + j0 + 1u]);
        const uint32_t s2 = uint32_t(safe_e[size_t(g) * 32u + j0 + 2u]);
        const uint32_t s3 = uint32_t(safe_e[size_t(g) * 32u + j0 + 3u]);
        uint32_t m4 = 0u;
        uint32_t u4 = 0u;
        const uint32_t col = (g << 5u) + j0;
        for (uint32_t t = 0u; t < C; ++t) {
            const uint32_t row = rows[t];
            const float4 x4 = *reinterpret_cast<const float4*>(
                mid + size_t(row) * size_t(K) + size_t(col));
            w4_classify_input(x4.x, s0, 1u, m4, u4);
            w4_classify_input(x4.y, s1, 2u, m4, u4);
            w4_classify_input(x4.z, s2, 4u, m4, u4);
            w4_classify_input(x4.w, s3, 8u, m4, u4);
        }
        uint32_t active_word = (m4 & 0xFu) << (chunk * 4u);
        uint32_t unsafe_word = (u4 & 0xFu) << (chunk * 4u);
        active_word |= w4_shfl_xor_u32(active_word, 4u);
        active_word |= w4_shfl_xor_u32(active_word, 2u);
        active_word |= w4_shfl_xor_u32(active_word, 1u);
        unsafe_word |= w4_shfl_xor_u32(unsafe_word, 4u);
        unsafe_word |= w4_shfl_xor_u32(unsafe_word, 2u);
        unsafe_word |= w4_shfl_xor_u32(unsafe_word, 1u);
        if (chunk == 0u) {
            active_word |= force_e[g];
            s_masks[g] = active_word;
        }
        if (unsafe_word != 0u) (void)atomicOr(&s_unsafe, unsafe_word);
    }
    __syncthreads();
    const uint32_t unsafe = s_unsafe;
    if (unsafe != 0u && tid < G) s_masks[tid] |= unsafe;
    __syncthreads();
    if (tid < G) masks[size_t(z) * G + tid] = s_masks[tid];
    if (tid < 32u) {
        uint32_t cnt = 0u;
        uint8_t* list = glists + (size_t(z) * 32u + tid) * G;
        for (uint32_t g = 0u; g < G; ++g) {
            if (((s_masks[g] >> tid) & 1u) != 0u) {
                list[cnt] = uint8_t(g);
                ++cnt;
            }
        }
        counts[size_t(z) * 32u + tid] = uint16_t(cnt);
        const uint32_t partner = w4_shfl_xor_u32(cnt, 16u);
        uint32_t key = (tid < 16u) ? (cnt + partner) : 0u;
        uint32_t id = tid;
        w4_bitonic_sort32(key, id);
        if (tid < 16u) {
            const uint32_t slot = (tid < 8u) ? (2u * tid) : (31u - 2u * tid);
            order[size_t(z) * 16u + slot] = uint8_t(id);
        }
    }
}

inline hipError_t relu2_launch_bitmask_build_v4(
    const float* mid, const uint32_t* force_masks, const uint8_t* safe_min_exp,
    const CompactRouteTable* route, uint32_t* masks, uint16_t* counts,
    uint8_t* glists, uint8_t* order, uint32_t* err_flag, uint32_t U, uint32_t M,
    uint32_t K, uint32_t top_k, uint32_t num_experts,
    hipStream_t stream = nullptr) {
    if (U == 0u) return hipSuccess;
    hipLaunchKernelGGL(relu2_bitmask_build_v4_kernel, dim3(U, 1u, 1u),
                       dim3(kBuildThreads, 1u, 1u), 0, stream, mid, force_masks,
                       safe_min_exp, route, masks, counts, glists, order,
                       err_flag, U, M, K, top_k, num_experts);
    return hipGetLastError();
}

inline hipError_t relu2_launch_w2_v4_dense(
    const float* mid, const uint8_t* nibbles, const uint8_t* scales,
    const uint8_t* expert_flags, const float* e2m1_lut,
    const CompactRouteTable* route, float* slot_partial, uint32_t* err_flag,
    uint32_t M, uint32_t N, uint32_t K, uint32_t top_k, uint32_t num_experts,
    uint32_t U, hipStream_t stream = nullptr) {
    if (U == 0u) return hipSuccess;
    const uint32_t gx = ceil_div_u32(N, kTileRows);
    hipLaunchKernelGGL(relu2_w2_v4_dense_kernel,
                       dim3(gx == 0u ? 1u : gx, 1u, U),
                       dim3(kBlockThreads, 1u, 1u), 0, stream, mid, nibbles,
                       scales, expert_flags, e2m1_lut, route, slot_partial,
                       err_flag, M, N, K, top_k, num_experts);
    return hipGetLastError();
}

inline hipError_t relu2_launch_w2_v4_gated(
    const float* mid, const uint8_t* nibbles, const uint8_t* scales,
    const uint8_t* expert_flags, const float* e2m1_lut,
    const CompactRouteTable* route, const uint16_t* counts,
    const uint8_t* glists, const uint8_t* order, float* slot_partial,
    uint32_t* err_flag, uint32_t M, uint32_t N, uint32_t K, uint32_t top_k,
    uint32_t num_experts, uint32_t U, hipStream_t stream = nullptr) {
    if (U == 0u) return hipSuccess;
    const uint32_t gx = ceil_div_u32(N, kTileRows);
    hipLaunchKernelGGL(relu2_w2_v4_gated_kernel,
                       dim3(gx == 0u ? 1u : gx, 1u, U),
                       dim3(kBlockThreads, 1u, 1u), 0, stream, mid, nibbles,
                       scales, expert_flags, e2m1_lut, route, counts, glists,
                       order, slot_partial, err_flag, M, N, K, top_k,
                       num_experts);
    return hipGetLastError();
}

} // namespace relu2w2
