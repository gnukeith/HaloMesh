// D189 NEGATIVE CONTROL MUTANT: intentionally broken union mask.
// Difference from w2_panel_224.hip: only token 0 contributes to the shared
// weight-load gate any_need (tokens 1..S-1's needed columns are dropped).
// Every other line is identical. Host tests must FAIL on this file; it must
// never be shipped or cross-built as a candidate.
//
// Launch contract (host-enforced before dispatch; kernel checks shape/grid):
//  * block=(256,1,1), grid=(ceil(N/64), panels, 1), dynamic shared 0;
//    wave32, RN-even FP32, matched denorm mode, no reassociation/contraction.
//  * lay[panel] is a 128-byte aligned D168 HMNL v1 record
//    [128 + G*(ss + 32*cs)], ss=128*ceil(N/128), col_bytes=(N+1)/2,
//    cs=128*ceil(col_bytes/128), block_stride=ss+32*cs;
//    host verifies D168 header/CRC32/FNV64/geometry/padding and inverse before
//    launch (the kernel trusts the body, as A139).
//  * masks/asc are [token*G(+g)], act [token*G*32 + g*32+j], y [token*N+n],
//    token slot = panel*S + s. Pointers non-null/aligned, buffers disjoint,
//    inputs immutable until stream completion. Clear status before dispatch;
//    check launch/stream and status before consuming; on failure discard the
//    whole batch and clear scratch.
//
// Contract:
//  * One whole-expert weight record lay[panel] is shared by S = 2 or 4 tokens
//    in that panel; no K-sharding, no multi-panel union, no implicit router or
//    gather or fallback.
//  * Per token arithmetic order is byte-for-byte A139's: 8 waves own g mod 8,
//    lane owns rows tile*64+2*lane and +1, j=0..31 chains q=(j/2)%4, tree
//    (p0+p1)+(p2+p3), ((v*asc)*ws), group add into sum, LDS partial[8][64] per
//    token, finish tree (v0+v2)+(v1+v3).
//  * Weight scale bytes are read/validated once per panel group. Weight nibble
//    byte is read once per column by the union gate
//      any_need = OR_s need_s,  need_s = live_s || preserve_zero_s
//    which is exactly whether any token needs the column. Each token's FMA
//    runs iff need_s (same as A139); the union mask only gates the shared load.
//  * Per-token asc/masks/act are validated independently with A139's status
//    bits, tails, signed-zero and preserve-zero semantics.
//  * Dense=true is the exact-compatible dense control: same masks/validation/
//    per-token FMA gating, every weight byte loaded unconditionally.
#ifndef HM_W2_PANEL_224_HIP
#define HM_W2_PANEL_224_HIP

#ifdef __HIPCC__
#include <hip/hip_runtime.h>
#if defined(__AMDGCN_WAVEFRONT_SIZE__) && __AMDGCN_WAVEFRONT_SIZE__ != 32
#error "hm_w2_panel_224 requires wave32"
#endif
#endif
#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__)
#error "hm_w2_panel_224 requires strict IEEE float semantics"
#endif
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif
#include <stdint.h>
#include <stddef.h>

namespace hm_panel224 {
enum Error : uint32_t { shape = 1, activity = 2, scale = 4, result = 8 };

static __device__ __forceinline__ float code(uint32_t c) {
    uint32_t m = c & 7u;
    uint32_t magnitude = m < 2u ? m * 0x3f000000u : (252u + m) << 22;
    return __builtin_bit_cast(float, magnitude | ((c & 8u) << 28));
}

template <int S, bool Dense>
static __device__ __forceinline__ uint32_t stage(
    float* partial, unsigned t, unsigned tile, size_t panel,
    const uint8_t* lay, const uint32_t* masks, const float* act, const float* asc,
    int N, int G, int K) {
    static_assert(S == 2 || S == 4, "panel size 2 or 4");
    const unsigned wave = t / 32u, lane = t % 32u;
    const unsigned n = tile * 64u + 2u * lane;
    const size_t ss = size_t((N + 127) / 128 * 128);
    const size_t cs = size_t(((N + 255) / 256) * 128);
    const size_t stride = ss + 32u * cs;
    const uint8_t* body = lay + panel * (size_t(128) + size_t(G) * stride) + 128u;
    const size_t base_token = panel * size_t(S);
    uint32_t bad = 0;
    float sum[S][2];
#if defined(__HIPCC__)
#pragma unroll
#endif
    for (int s = 0; s < S; ++s) {
        sum[s][0] = 0.f;
        sum[s][1] = 0.f;
    }
    for (int g = int(wave); g < G; g += 8) {
        const uint8_t* block = body + size_t(g) * stride;
        const unsigned used = g == G - 1 ? unsigned(K - 32 * g) : 32u;
        uint16_t sc;
        __builtin_memcpy(&sc, __builtin_assume_aligned(block + n, 2), 2);
        if ((sc & 255u) == 255u || (sc >> 8) == 255u) bad |= scale;

        float asc_v[S];
        uint32_t m[S];
        float p[S][2][4];
#if defined(__HIPCC__)
#pragma unroll
#endif
        for (int s = 0; s < S; ++s) {
            const size_t a = (base_token + size_t(s)) * size_t(G) + size_t(g);
            const float av = asc[a];
            const uint32_t ab = __builtin_bit_cast(uint32_t, av);
            if (ab == 0u || ab >= 0x7f800000u || ((ab & 0x7fffffu) && (ab & (ab - 1u))))
                bad |= scale;
            asc_v[s] = av;
            const uint32_t mv = masks[a];
            m[s] = mv;
            if (mv & ~(0xffffffffu >> (32u - used))) bad |= activity;
#if defined(__HIPCC__)
#pragma unroll
#endif
            for (int i = 0; i < 2; ++i)
#if defined(__HIPCC__)
#pragma unroll
#endif
                for (int q = 0; q < 4; ++q) p[s][i][q] = 0.f;
        }

        bool preserve[S];
#if defined(__HIPCC__)
#pragma unroll
#endif
        for (int s = 0; s < S; ++s) preserve[s] = false;

        for (unsigned j = 0; j < 32u; ++j) {
            float x[S];
            bool need[S];
            bool any_need = false;
#if defined(__HIPCC__)
#pragma unroll
#endif
            for (int s = 0; s < S; ++s) {
                const size_t a = (base_token + size_t(s)) * size_t(G) + size_t(g);
                const float xv = act[32u * a + j];
                x[s] = xv;
                const uint32_t mag = __builtin_bit_cast(uint32_t, xv) & 0x7fffffffu;
                const bool live = ((m[s] >> j) & 1u) != 0u;
                if (mag >= 0x7f800000u || (mag && (!live || j >= used))) bad |= activity;
                // Below 2^-102 the next FMA can round to -0 or a subnormal;
                // from then on even a dead column may need the original weight.
                const bool tiny = mag != 0u && mag < (25u << 23);
                preserve[s] = preserve[s] || tiny;
                need[s] = live || preserve[s];
                any_need = any_need || (s == 0 && need[s]); // MUTANT: drops tokens 1..S-1
            }
            if (!Dense && !any_need) continue;
            const uint8_t b = block[ss + j * cs + n / 2u];
            const unsigned q = (j / 2u) % 4u;
#if defined(__HIPCC__)
#pragma unroll
#endif
            for (int s = 0; s < S; ++s) {
                if (!need[s]) continue;
                p[s][0][q] = __fmaf_rn(x[s], code(b), p[s][0][q]);
                p[s][1][q] = __fmaf_rn(x[s], code(b >> 4), p[s][1][q]);
            }
        }
#if defined(__HIPCC__)
#pragma unroll
#endif
        for (int s = 0; s < S; ++s) {
#if defined(__HIPCC__)
#pragma unroll
#endif
            for (unsigned i = 0; i < 2u; ++i) {
                const unsigned sbyte = (sc >> (8u * i)) & 255u;
                const float ws =
                    __builtin_bit_cast(float, sbyte ? sbyte << 23 : 0x00400000u);
                const float v = __fadd_rn(__fadd_rn(p[s][i][0], p[s][i][1]),
                                          __fadd_rn(p[s][i][2], p[s][i][3]));
                sum[s][i] = __fadd_rn(sum[s][i], __fmul_rn(__fmul_rn(v, asc_v[s]), ws));
            }
        }
    }
#if defined(__HIPCC__)
#pragma unroll
#endif
    for (int s = 0; s < S; ++s) {
        partial[(s * 8 + int(wave)) * 64 + int(lane)] = sum[s][0];
        partial[(s * 8 + int(wave)) * 64 + int(lane) + 32] = sum[s][1];
    }
    return bad;
}

template <int S>
static __device__ __forceinline__ uint32_t finish(
    const float* partial, unsigned t, unsigned tile, size_t panel, float* y, unsigned N) {
    static_assert(S == 2 || S == 4, "panel size 2 or 4");
    const unsigned n = tile * 64u + t;
    if (t >= 64u || n >= N) return 0;
    const unsigned col = t / 2u + (t % 2u) * 32u;
    uint32_t bad = 0;
#if defined(__HIPCC__)
#pragma unroll
#endif
    for (int s = 0; s < S; ++s) {
        const float* p = partial + s * 8 * 64;
        float v[4];
        for (unsigned i = 0; i < 4u; ++i)
            v[i] = __fadd_rn(p[i * 64 + col], p[(i + 4u) * 64 + col]);
        const float z = __fadd_rn(__fadd_rn(v[0], v[2]), __fadd_rn(v[1], v[3]));
        if ((__builtin_bit_cast(uint32_t, z) & 0x7fffffffu) >= 0x7f800000u) {
            bad |= result;
            continue;
        }
        y[(panel * size_t(S) + size_t(s)) * size_t(N) + n] = z;
    }
    return bad;
}
} // namespace hm_panel224

template <int S, int G_MAX, bool Dense>
__global__ void hm_w2_panel224_fast8(const uint8_t* lay, const uint32_t* masks,
                                     const float* act, const float* asc, float* y,
                                     int N, int G, int K_live, uint32_t* err_flag) {
    static_assert(S == 2 || S == 4, "panel size 2 or 4");
    static_assert(G_MAX > 0 && G_MAX <= 1000000);
    if (N <= 0 || N > 1000000 || G <= 0 || G > G_MAX ||
        K_live <= (G - 1) * 32 || K_live > G * 32 ||
        blockDim.x != 256 || blockDim.y != 1 || blockDim.z != 1 ||
        gridDim.x != unsigned((N + 63) / 64) || gridDim.z != 1 || gridDim.y == 0u) {
        atomicOr(err_flag, uint32_t(hm_panel224::shape));
        return;
    }
    __shared__ float partial[S * 8 * 64];
    uint32_t bad = hm_panel224::stage<S, Dense>(
        partial, threadIdx.x, blockIdx.x, blockIdx.y,
        lay, masks, act, asc, N, G, K_live);
    __syncthreads();
    bad |= hm_panel224::finish<S>(partial, threadIdx.x, blockIdx.x, blockIdx.y, y, N);
    if (bad) atomicOr(err_flag, bad);
}

#ifdef __HIPCC__
template __global__ void hm_w2_panel224_fast8<2, 224, false>(
    const uint8_t*, const uint32_t*, const float*, const float*, float*, int, int, int,
    uint32_t*);
template __global__ void hm_w2_panel224_fast8<4, 224, false>(
    const uint8_t*, const uint32_t*, const float*, const float*, float*, int, int, int,
    uint32_t*);
template __global__ void hm_w2_panel224_fast8<2, 224, true>(
    const uint8_t*, const uint32_t*, const float*, const float*, float*, int, int, int,
    uint32_t*);
template __global__ void hm_w2_panel224_fast8<4, 224, true>(
    const uint8_t*, const uint32_t*, const float*, const float*, float*, int, int, int,
    uint32_t*);
#endif
#endif
