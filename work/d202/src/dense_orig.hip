// HMNL v1 dense W2 control, one contiguous record per slot.
// Same layout, per-row grouping, scale order, denorm/signed-zero contract,
// tails and validation as A139's fast8 kernel, with no mask argument, no mask
// loads and no mask checks. Tile 128 rows (4 rows/lane, 8 waves = g mod 8).
// Launch contract documented in REPORT.md:
//   block (256,1,1), grid (ceil(N/128), U, 1), dynamic shared 0;
//   little-endian wave32, RNE FP32, strict separate add/mul/FMA, IEEE denorms,
//   no reassociation/contraction. Single HMNL v1 layout copy in `lay`.
// Coordinator cross-build (dev host only, not run here):
//   hipcc -O3 -DNDEBUG -std=c++20 -Wall -Wextra -Werror -ffp-contract=off
//     -fno-fast-math -fno-gpu-flush-denormals-to-zero
//     -Xclang -fdenormal-fp-math-f32=ieee -mno-wavefrontsize64
//     --offload-arch=gfx1151 -c w2_dense.hip -o w2_dense.o
#ifdef __HIPCC__
#include <hip/hip_runtime.h>
#if defined(__AMDGCN_WAVEFRONT_SIZE__) && __AMDGCN_WAVEFRONT_SIZE__ != 32
#error "wave32 required"
#endif
#endif
#if defined(__FAST_MATH__)
#error "strict IEEE float semantics required"
#endif
#include <stdint.h>
#include <stddef.h>

namespace hm_dn {
enum Error : uint32_t { shape = 1, activity = 2, scale = 4, result = 8 };

static __device__ __forceinline__ float code(uint32_t c) {
    uint32_t m = c & 7u;
    uint32_t magnitude = m < 2u ? m * 0x3f000000u : (252u + m) << 22u;
    return __builtin_bit_cast(float, magnitude | ((c & 8u) << 28u));
}

// One wave owns g mod 8. Consecutive lanes load consecutive 16-bit words of
// four row nibbles per column; scales are 32-bit words of four row scales.
static __device__ __forceinline__ uint32_t stage(
    float partial[8][128], unsigned t, unsigned tile, size_t slot,
    const uint8_t* lay, const float* act, const float* asc,
    int N, int G, int K_live) {
    const unsigned wave = t / 32u;
    const unsigned lane = t % 32u;
    const size_t ss = ((size_t)N + 127u) / 128u * 128u;
    const size_t cs = ((size_t)N + 255u) / 256u * 128u;
    const size_t stride = ss + 32u * cs;
    const uint8_t* body = lay + slot * (128u + size_t(G) * stride) + 128u;
    const size_t lane_byte = size_t(tile) * 64u + 2u * size_t(lane);
    const size_t row_off = size_t(tile) * 128u + 4u * size_t(lane);
    uint32_t bad = 0u;
    float sum[4]{};
    for (int g = int(wave); g < G; g += 8) {
        const size_t a = slot * size_t(G) + size_t(g);
        const uint8_t* block = body + size_t(g) * stride;

        uint32_t sw;
        __builtin_memcpy(&sw, __builtin_assume_aligned(block + row_off, 4), 4);
        if ((sw & 0xffu) == 0xffu || ((sw >> 8u) & 0xffu) == 0xffu ||
            ((sw >> 16u) & 0xffu) == 0xffu || (sw >> 24u) == 0xffu)
            bad |= scale;

        const float asc_value = asc[a];
        const uint32_t ab = __builtin_bit_cast(uint32_t, asc_value);
        if (ab == 0u || ab >= 0x7f800000u ||
            ((ab & 0x7fffffu) && (ab & (ab - 1u))))
            bad |= scale;

        const unsigned used = g == G - 1 ? unsigned(K_live - 32 * g) : 32u;
        float p[4][4]{};
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll 8
#endif
        for (unsigned j = 0u; j < 32u; ++j) {
            const float x = act[size_t(32u) * a + size_t(j)];
            const uint32_t mag =
                __builtin_bit_cast(uint32_t, x) & 0x7fffffffu;
            if (mag >= 0x7f800000u || (mag != 0u && j >= used))
                bad |= activity;
            uint16_t w16;
            __builtin_memcpy(
                &w16,
                __builtin_assume_aligned(block + ss + size_t(j) * cs + lane_byte, 2),
                2);
            const uint32_t b = uint32_t(w16);
            const unsigned q = (j >> 1u) & 3u;
            p[0][q] = __fmaf_rn(x, code(b & 15u), p[0][q]);
            p[1][q] = __fmaf_rn(x, code((b >> 4u) & 15u), p[1][q]);
            p[2][q] = __fmaf_rn(x, code((b >> 8u) & 15u), p[2][q]);
            p[3][q] = __fmaf_rn(x, code((b >> 12u) & 15u), p[3][q]);
        }
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
        for (unsigned r = 0u; r < 4u; ++r) {
            const uint32_t s = (sw >> (8u * r)) & 0xffu;
            const float ws =
                __builtin_bit_cast(float, s ? (s << 23u) : 0x00400000u);
            const float v =
                __fadd_rn(__fadd_rn(p[r][0], p[r][1]), __fadd_rn(p[r][2], p[r][3]));
            const float term = __fmul_rn(__fmul_rn(v, asc_value), ws);
            sum[r] = __fadd_rn(sum[r], term);
        }
    }
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
    for (unsigned r = 0u; r < 4u; ++r) {
        const unsigned idx = r * 32u + ((lane + 8u * r) & 31u);
        partial[wave][idx] = sum[r];
    }
    return bad;
}

static __device__ __forceinline__ uint32_t finish(
    const float partial[8][128], unsigned t, unsigned tile, size_t slot,
    float* y, unsigned N) {
    const unsigned n = tile * 128u + t;
    if (t >= 128u || n >= N) return 0u;
    const unsigned r = t & 3u;
    const unsigned l = t >> 2u;
    const unsigned idx = r * 32u + ((l + 8u * r) & 31u);
    float v[4];
    for (unsigned i = 0u; i < 4u; ++i)
        v[i] = __fadd_rn(partial[i][idx], partial[i + 4u][idx]);
    const float z =
        __fadd_rn(__fadd_rn(v[0], v[2]), __fadd_rn(v[1], v[3]));
    if ((__builtin_bit_cast(uint32_t, z) & 0x7fffffffu) >= 0x7f800000u)
        return result;
    y[slot * size_t(N) + size_t(n)] = z;
    return 0u;
}
} // namespace hm_dn

template<int G_MAX>
__global__ void hm_w2_dense(const uint8_t* lay, const float* act,
                            const float* asc, float* y, int N, int G,
                            int K_live, uint32_t* err_flag) {
    static_assert(G_MAX > 0 && G_MAX <= 1000000);
    if (N <= 0 || N > 1000000 || G <= 0 || G > G_MAX ||
        K_live <= (G - 1) * 32 || K_live > G * 32 || blockDim.x != 256u ||
        blockDim.y != 1u || blockDim.z != 1u ||
        gridDim.x != unsigned((N + 127) / 128) || gridDim.y == 0u ||
        gridDim.z != 1u) {
        atomicOr(err_flag, uint32_t(hm_dn::shape));
        return;
    }
    __shared__ float partial[8][128];
    uint32_t bad = hm_dn::stage(partial, threadIdx.x, blockIdx.x, blockIdx.y,
                                lay, act, asc, N, G, K_live);
    __syncthreads();
    bad |= hm_dn::finish(partial, threadIdx.x, blockIdx.x, blockIdx.y, y,
                         unsigned(N));
    if (bad) atomicOr(err_flag, bad);
}

#ifdef __HIPCC__
template __global__ void hm_w2_dense<224>(const uint8_t*, const float*,
                                         const float*, float*, int, int, int,
                                         uint32_t*);
#endif
