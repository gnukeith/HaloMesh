// HMNL v1 unmasked dense W2 challenger: 2 rows/lane (tile 64), 8 waves own
// g mod 8, no mask arg. Exact row arithmetic/order and validation of e224
// dense.hip (4 rows/lane) and reference.hip (2 rows/lane sparse).
// Launch: block (256,1,1), grid (ceil(N/64), U, 1), dynamic shared 0.
#ifdef __HIPCC__
#include <hip/hip_runtime.h>
#if defined(__AMDGCN_WAVEFRONT_SIZE__) && __AMDGCN_WAVEFRONT_SIZE__ != 32
#error "wave32 required"
#endif
#endif
#if defined(__FAST_MATH__)
#error "strict IEEE float semantics required"
#endif
// Coordinator cross-build (dev host):
//   hipcc -O3 -DNDEBUG -std=c++20 -Wall -Wextra -Werror -ffp-contract=off
//     -fno-fast-math -fno-gpu-flush-denormals-to-zero
//     -Xclang -fdenormal-fp-math-f32=ieee -mno-wavefrontsize64
//     --offload-arch=gfx1151 -c w2_dense2.hip -o w2_dense2.o
#include <stdint.h>
#include <stddef.h>

namespace hm_dn2 {
enum Error : uint32_t { shape = 1, activity = 2, scale = 4, result = 8 };

static __device__ __forceinline__ float code(uint32_t c) {
    uint32_t m = c & 7u;
    uint32_t magnitude = m < 2u ? m * 0x3f000000u : (252u + m) << 22u;
    return __builtin_bit_cast(float, magnitude | ((c & 8u) << 28u));
}

// One wave owns g mod 8. Consecutive lanes load consecutive 16-bit scale
// words and 8-bit row-pair nibble bytes at the same j.
static __device__ __forceinline__ uint32_t stage(
    float partial[8][64], unsigned t, unsigned tile, unsigned blocks,
    size_t slot, const uint8_t* lay, const float* act, const float* asc,
    int N, int G, int K_live) {
    const unsigned wave = t / 32u;
    const unsigned lane = t % 32u;
    const unsigned n = tile * 64u + 2u * lane;
    const size_t ss = ((size_t)N + 127u) / 128u * 128u;
    const size_t cs = ((size_t)N + 255u) / 256u * 128u;
    const size_t stride = ss + 32u * cs;
    const uint8_t* body = lay + slot * (128u + size_t(G) * stride) + 128u;
    // Dense-4 validates the whole 128-row scale supertile. Every 2-row tile
    // with an odd sibling does the same across the pair; only an unpaired
    // final low tile (odd block count) reads the sibling's 64 pad scales.
    const bool pad_sib = (blocks & 1u) != 0u && tile == blocks - 1u;
    uint32_t bad = 0u;
    float sum[2]{};
    for (int g = int(wave); g < G; g += 8) {
        const size_t a = slot * size_t(G) + size_t(g);
        const uint8_t* block = body + size_t(g) * stride;

        uint16_t sc;
        __builtin_memcpy(&sc, __builtin_assume_aligned(block + n, 2), 2);
        if ((sc & 0xffu) == 0xffu || (sc >> 8u) == 0xffu)
            bad |= scale;
        if (pad_sib) {
            uint16_t pad;
            __builtin_memcpy(&pad, __builtin_assume_aligned(block + n + 64u, 2), 2);
            if ((pad & 0xffu) == 0xffu || (pad >> 8u) == 0xffu)
                bad |= scale;
        }

        const float asc_value = asc[a];
        const uint32_t ab = __builtin_bit_cast(uint32_t, asc_value);
        if (ab == 0u || ab >= 0x7f800000u ||
            ((ab & 0x7fffffu) && (ab & (ab - 1u))))
            bad |= scale;

        const unsigned used = g == G - 1 ? unsigned(K_live - 32 * g) : 32u;
        const uint8_t* nb = block + ss + (n >> 1u);
        float p[2][4]{};
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll 8
#endif
        for (unsigned j = 0u; j < 32u; ++j) {
            const float x = act[size_t(32u) * a + size_t(j)];
            const uint32_t mag =
                __builtin_bit_cast(uint32_t, x) & 0x7fffffffu;
            if (mag >= 0x7f800000u || (mag != 0u && j >= used))
                bad |= activity;
            const uint8_t b = nb[size_t(j) * cs];
            const unsigned q = (j >> 1u) & 3u;
            p[0][q] = __fmaf_rn(x, code(b & 15u), p[0][q]);
            p[1][q] = __fmaf_rn(x, code(b >> 4u), p[1][q]);
        }
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
        for (unsigned r = 0u; r < 2u; ++r) {
            const uint32_t s = (sc >> (8u * r)) & 0xffu;
            const float ws =
                __builtin_bit_cast(float, s ? (s << 23u) : 0x00400000u);
            const float v =
                __fadd_rn(__fadd_rn(p[r][0], p[r][1]), __fadd_rn(p[r][2], p[r][3]));
            const float term = __fmul_rn(__fmul_rn(v, asc_value), ws);
            sum[r] = __fadd_rn(sum[r], term);
        }
    }
    partial[wave][lane] = sum[0];
    partial[wave][lane + 32u] = sum[1];
    return bad;
}

static __device__ __forceinline__ uint32_t finish(
    const float partial[8][64], unsigned t, unsigned tile, size_t slot,
    float* y, unsigned N) {
    const unsigned n = tile * 64u + t;
    if (t >= 64u || n >= N) return 0u;
    const unsigned col = t / 2u + (t % 2u) * 32u;
    float v[4];
    for (unsigned i = 0u; i < 4u; ++i)
        v[i] = __fadd_rn(partial[i][col], partial[i + 4u][col]);
    const float z =
        __fadd_rn(__fadd_rn(v[0], v[2]), __fadd_rn(v[1], v[3]));
    if ((__builtin_bit_cast(uint32_t, z) & 0x7fffffffu) >= 0x7f800000u)
        return result;
    y[slot * size_t(N) + size_t(n)] = z;
    return 0u;
}
} // namespace hm_dn2

template<int G_MAX>
__global__ void hm_w2_dense2(const uint8_t* lay, const float* act,
                             const float* asc, float* y, int N, int G,
                             int K_live, uint32_t* err_flag) {
    static_assert(G_MAX > 0 && G_MAX <= 1000000);
    const unsigned blocks = unsigned((N + 63) / 64);
    if (N <= 0 || N > 1000000 || G <= 0 || G > G_MAX ||
        K_live <= (G - 1) * 32 || K_live > G * 32 || blockDim.x != 256u ||
        blockDim.y != 1u || blockDim.z != 1u ||
        gridDim.x != blocks || gridDim.y == 0u || gridDim.z != 1u) {
        atomicOr(err_flag, uint32_t(hm_dn2::shape));
        return;
    }
    __shared__ float partial[8][64];
    uint32_t bad = hm_dn2::stage(partial, threadIdx.x, blockIdx.x, blocks,
                                 blockIdx.y, lay, act, asc, N, G, K_live);
    __syncthreads();
    bad |= hm_dn2::finish(partial, threadIdx.x, blockIdx.x, blockIdx.y, y,
                          unsigned(N));
    if (bad) atomicOr(err_flag, bad);
}

#ifdef __HIPCC__
template __global__ void hm_w2_dense2<224>(const uint8_t*, const float*,
                                           const float*, float*, int, int, int,
                                           uint32_t*);
#endif
