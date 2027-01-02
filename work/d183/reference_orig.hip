// HMNL v1, one contiguous record per slot. See REPORT.md for launch preconditions.
#ifdef __HIPCC__
#include <hip/hip_runtime.h>
#if defined(__AMDGCN_WAVEFRONT_SIZE__) && __AMDGCN_WAVEFRONT_SIZE__ != 32
#error "wave32 required"
#endif
#endif
#include <stdint.h>
#include <stddef.h>

namespace hm_nm {
enum Error : uint32_t { shape = 1, activity = 2, scale = 4, result = 8 };

static __device__ __forceinline__ float code(uint32_t c) {
    uint32_t m = c & 7;
    uint32_t magnitude = m < 2 ? m * 0x3f000000u : (252 + m) << 22;
    return __builtin_bit_cast(float, magnitude | ((c & 8) << 28));
}

// One wave owns g mod 8. Consecutive lanes load consecutive bytes for the same j.
static __device__ __forceinline__ uint32_t stage(
    float partial[8][64], unsigned t, unsigned tile, size_t slot,
    const uint8_t* lay, const uint32_t* masks, const float* act, const float* asc,
    int N, int G, int K) {
    const unsigned wave = t / 32, lane = t % 32;
    const unsigned n = tile * 64 + 2 * lane;
    const size_t ss = (N + 127) / 128 * 128, cs = (N + 255) / 256 * 128;
    const size_t stride = ss + 32 * cs;
    const uint8_t* body = lay + slot * (128 + G * stride) + 128;
    uint32_t bad = 0;
    float sum[2]{};
    for (int g = wave; g < G; g += 8) {
        const size_t a = slot * G + g;
        const uint8_t* block = body + g * stride;
        // HMNL pads scale and nibble rows to at least the end of this tile.
        uint16_t sc;
        __builtin_memcpy(&sc, __builtin_assume_aligned(block + n, 2), 2);
        if ((sc & 255) == 255 || (sc >> 8) == 255) bad |= scale;
        const uint32_t ab = __builtin_bit_cast(uint32_t, asc[a]);
        if (ab == 0 || ab >= 0x7f800000u || ((ab & 0x7fffffu) && (ab & (ab - 1))))
            bad |= scale;

        const uint32_t mask = masks[a];
        const unsigned used = g == G - 1 ? K - 32 * g : 32;
        if (mask & ~(0xffffffffu >> (32 - used))) bad |= activity;
        float p[2][4]{};
        bool preserve_zero = false;
#if defined(__HIPCC__)
#pragma unroll 8
#endif
        for (unsigned j = 0; j < 32; ++j) {
            const float x = act[32 * a + j];
            const uint32_t mag = __builtin_bit_cast(uint32_t, x) & 0x7fffffffu;
            const bool live = (mask >> j) & 1;
            if (mag >= 0x7f800000u || (mag && (!live || j >= used))) bad |= activity;
            // Below 2^-102 the next FMA can round to -0 or a subnormal.
            // From then on even a zero input may need the original weight sign.
            preserve_zero |= mag != 0 && mag < (25u << 23);
            if (!live && !preserve_zero) continue;
            const uint8_t b = block[ss + j * cs + n / 2];
            const unsigned q = (j / 2) % 4;
            p[0][q] = __fmaf_rn(x, code(b), p[0][q]);
            p[1][q] = __fmaf_rn(x, code(b >> 4), p[1][q]);
        }
        for (unsigned i = 0; i < 2; ++i) {
            const unsigned s = (sc >> (8 * i)) & 255;
            const float ws = __builtin_bit_cast(float, s ? s << 23 : 0x00400000u);
            const float v = __fadd_rn(__fadd_rn(p[i][0], p[i][1]), __fadd_rn(p[i][2], p[i][3]));
            sum[i] = __fadd_rn(sum[i], __fmul_rn(__fmul_rn(v, asc[a]), ws));
        }
    }
    partial[wave][lane] = sum[0];
    partial[wave][lane + 32] = sum[1];
    return bad;
}

static __device__ __forceinline__ uint32_t finish(
    const float partial[8][64], unsigned t, unsigned tile, size_t slot, float* y, unsigned N) {
    const unsigned n = tile * 64 + t;
    if (t >= 64 || n >= N) return 0;
    const unsigned col = t / 2 + (t % 2) * 32;
    float v[4];
    for (unsigned i = 0; i < 4; ++i)
        v[i] = __fadd_rn(partial[i][col], partial[i + 4][col]);
    const float z = __fadd_rn(__fadd_rn(v[0], v[2]), __fadd_rn(v[1], v[3]));
    if ((__builtin_bit_cast(uint32_t, z) & 0x7fffffffu) >= 0x7f800000u) return result;
    y[slot * N + n] = z;
    return 0;
}
} // namespace hm_nm

template<int G_MAX>
__global__ void hm_w2_nm_fast8(const uint8_t* lay, const uint32_t* masks,
                               const float* act, const float* asc, float* y,
                               int N, int G, int K_live, uint32_t* err_flag) {
    static_assert(G_MAX > 0 && G_MAX <= 1000000);
    if (N <= 0 || N > 1000000 || G <= 0 || G > G_MAX || K_live <= (G - 1) * 32 ||
        K_live > G * 32 || blockDim.x != 256 || blockDim.y != 1 || blockDim.z != 1 ||
        gridDim.x != unsigned((N + 63) / 64) || gridDim.z != 1) {
        atomicOr(err_flag, uint32_t(hm_nm::shape));
        return;
    }
    __shared__ float partial[8][64];
    uint32_t bad = hm_nm::stage(partial, threadIdx.x, blockIdx.x, blockIdx.y,
                                lay, masks, act, asc, N, G, K_live);
    __syncthreads();
    bad |= hm_nm::finish(partial, threadIdx.x, blockIdx.x, blockIdx.y, y, N);
    if (bad) atomicOr(err_flag, bad);
}

#ifdef __HIPCC__
template __global__ void hm_w2_nm_fast8<224>(const uint8_t*, const uint32_t*, const float*,
                                           const float*, float*, int, int, int, uint32_t*);
#endif
