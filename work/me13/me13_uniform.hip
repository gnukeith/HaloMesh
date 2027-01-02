// ME13, source-only.  NOT COMPILED IN THIS STUDY (no HIP build is authorized
// here).  Drop-in sibling of Q/e224/w2.hip: same HMNL v1 whole-expert record,
// same launch contract, same FP32 expression tree, same error bits.
//
// What changes: one device-resident, block-uniform branch per whole-expert
// record chooses between
//   sparse arm : gate the nibble load on liveness (A139 behaviour), and
//   dense  arm : read every nibble byte of the record.
// The choice is made by a pre-pass over all G mask words that every block of
// the record runs redundantly.  There is no host round trip, no second launch,
// no geometry switch, and no change to any output bit.
//
// What deliberately does NOT change:
//   * Both arms still load the mask, still check mask-vs-used, and still check
//     per-j liveness.  Q/e224/dense.hip does none of these; fusing it as-is
//     would silently accept a nonzero activation on a mask-dead lane and would
//     change the output bits on such an input (measured, host, work/me13).
//   * Both arms still read and validate the E8M0 scale pair of every group,
//     dead or not, and still add the group's signed-zero term.  HMNL v1 has no
//     pack-time all_scales_normal flag, so a fully dead group may not skip its
//     scale read without weakening a check.
//   * preserve_zero is kept exactly as pinned.  The host study found it is not
//     load-bearing for the output bits of this expression tree, but that is a
//     change for ME12 to make, not one to smuggle in here.
//   * No new error bit.  A record that is not the native whole-expert record
//     sets the existing shape bit; it never falls back to either arm.
//
// Launch contract (unchanged from hm_w2_nm_fast8):
//   block (256,1,1), grid (ceil(N/64), U, 1), wave32, RNE FP32,
//   strict separate add/mul/FMA, IEEE denorms, no reassociation/contraction.
// Extra cost over hm_w2_nm_fast8, per block:
//   + G*4 B of global mask reads (896 B at G=224), cached in LDS,
//   + G popcounts, + one 256-thread reduction, + two barriers,
//   + 896 B of LDS on top of the 2048 B partial array (2944 B total),
//   + register allocation bounded below by the larger of the two arms.

#ifdef __HIPCC__
#include <hip/hip_runtime.h>
#if defined(__AMDGCN_WAVEFRONT_SIZE__) && __AMDGCN_WAVEFRONT_SIZE__ != 32
#error "wave32 required"
#endif
#endif
#if defined(__FAST_MATH__)
#error "strict IEEE float semantics required"
#endif
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif
#include <stdint.h>
#include <stddef.h>

namespace hm_me13 {
enum Error : uint32_t { shape = 1, activity = 2, scale = 4, result = 8 };

// G_MAX is the native whole-expert group count (7168 / 32).
constexpr int kGMax = 224;
constexpr int kLiveMax = kGMax * 32;   // 7168

static __device__ __forceinline__ float code(uint32_t c) {
    uint32_t m = c & 7u;
    uint32_t magnitude = m < 2u ? m * 0x3f000000u : (252u + m) << 22u;
    return __builtin_bit_cast(float, magnitude | ((c & 8u) << 28u));
}

static __device__ __forceinline__ uint32_t used_mask_of(int g, int G, int K_live) {
    const unsigned used = g == G - 1 ? unsigned(K_live - 32 * g) : 32u;
    return used >= 32u ? 0xffffffffu : ((1u << used) - 1u);
}

// Per-group work shared by both arms.  The gate flag is the only difference:
// it selects whether a dead lane may skip its nibble load.  Every validation
// runs in both arms.
static __device__ __forceinline__ uint32_t group_work(
    float sum[2], unsigned lane_n, size_t a, int g, int G, int K_live,
    const uint8_t* block, const uint32_t* smask, const float* act, const float* asc,
    bool gate, size_t ss, size_t cs) {
    uint32_t bad = 0u;
    const uint32_t mask = smask[g];                 // LDS copy, filled by the pre-pass
    const unsigned used = g == G - 1 ? unsigned(K_live - 32 * g) : 32u;
    if (mask & ~used_mask_of(g, G, K_live)) bad |= activity;

    uint16_t sc;
    __builtin_memcpy(&sc, __builtin_assume_aligned(block + lane_n, 2), 2);
    if ((sc & 255u) == 255u || (sc >> 8u) == 255u) bad |= scale;
    const uint32_t ab = __builtin_bit_cast(uint32_t, asc[a]);
    if (ab == 0u || ab >= 0x7f800000u || ((ab & 0x7fffffu) && (ab & (ab - 1u))))
        bad |= scale;

    float p[2][4]{};
    bool preserve_zero = false;
#if defined(__HIPCC__)
#pragma unroll 8
#endif
    for (unsigned j = 0u; j < 32u; ++j) {
        const float x = act[32u * a + j];
        const uint32_t mag = __builtin_bit_cast(uint32_t, x) & 0x7fffffffu;
        const bool live = (mask >> j) & 1u;
        if (mag >= 0x7f800000u || (mag && (!live || j >= used))) bad |= activity;
        if (gate) {
            preserve_zero |= mag != 0u && mag < (25u << 23);
            if (!live && !preserve_zero) continue;
        }
        const uint8_t b = block[ss + j * cs + lane_n / 2u];
        const unsigned q = (j / 2u) % 4u;
        p[0][q] = __fmaf_rn(x, code(b), p[0][q]);
        p[1][q] = __fmaf_rn(x, code(b >> 4), p[1][q]);
    }
    for (unsigned i = 0u; i < 2u; ++i) {
        const unsigned s = (sc >> (8u * i)) & 255u;
        const float ws = __builtin_bit_cast(float, s ? s << 23 : 0x00400000u);
        const float v = __fadd_rn(__fadd_rn(p[i][0], p[i][1]),
                                  __fadd_rn(p[i][2], p[i][3]));
        sum[i] = __fadd_rn(sum[i], __fmul_rn(__fmul_rn(v, asc[a]), ws));
    }
    return bad;
}

static __device__ __forceinline__ uint32_t finish(
    const float partial[8][64], unsigned t, unsigned tile, size_t slot, float* y,
    unsigned N) {
    const unsigned n = tile * 64u + t;
    if (t >= 64u || n >= N) return 0u;
    const unsigned col = t / 2u + (t % 2u) * 32u;
    float v[4];
    for (unsigned i = 0u; i < 4u; ++i)
        v[i] = __fadd_rn(partial[i][col], partial[i + 4u][col]);
    const float z = __fadd_rn(__fadd_rn(v[0], v[2]), __fadd_rn(v[1], v[3]));
    if ((__builtin_bit_cast(uint32_t, z) & 0x7fffffffu) >= 0x7f800000u) return result;
    y[slot * size_t(N) + n] = z;
    return 0u;
}
}  // namespace hm_me13

// dense_threshold is an absolute live-pair count, not a fraction: the arm is
// dense iff A >= dense_threshold, where A = sum_g popcount(mask_g & used_g).
// Integer compare only, so no FP enters the decision.  dense_threshold = 0
// always picks dense; dense_threshold = kLiveMax+1 always picks sparse.
template <int G_MAX>
__global__ void hm_w2_me13_uniform(const uint8_t* lay, const uint32_t* masks,
                                   const float* act, const float* asc, float* y,
                                   int N, int G, int K_live,
                                   uint32_t dense_threshold, uint32_t* err_flag) {
    static_assert(G_MAX == hm_me13::kGMax, "pinned to the native group count");
    // Native whole-expert record only.  A K-sharded record (G = 75/75/74) or a
    // shared/dense BF16 record must not reach either arm: refuse, do not fall
    // back.  Reuses the existing shape bit so no new error contract is added.
    if (N != 1536 || G != hm_me13::kGMax || K_live != hm_me13::kLiveMax ||
        blockDim.x != 256u || blockDim.y != 1u || blockDim.z != 1u ||
        gridDim.x != unsigned((N + 63) / 64) || gridDim.z != 1u) {
        atomicOr(err_flag, uint32_t(hm_me13::shape));
        return;
    }
    __shared__ float partial[8][64];
    __shared__ uint32_t smask[hm_me13::kGMax];   // +896 B of LDS
    __shared__ uint32_t sA;

    const unsigned t = threadIdx.x;
    // ---- pre-pass: one branch per whole-expert record, device resident ----
    if (t == 0u) sA = 0u;
    __syncthreads();
    if (t < unsigned(G)) {
        const uint32_t m = masks[blockIdx.y * size_t(G) + t];
        smask[t] = m;
        atomicAdd(&sA, uint32_t(__builtin_popcount(
                           m & hm_me13::used_mask_of(int(t), G, K_live))));
    }
    __syncthreads();
    const bool dense = sA >= dense_threshold;   // loop invariant: block uniform

    // ---- stage(): identical in both arms except for the load gate ----
    const unsigned wave = t / 32u, lane = t % 32u;
    const size_t ss = (size_t(N) + 127u) / 128u * 128u;
    const size_t cs = (size_t(N) + 255u) / 256u * 128u;
    const size_t stride = ss + 32u * cs;
    const uint8_t* body = lay + blockIdx.y * (128u + size_t(G) * stride) + 128u;
    const unsigned lane_n = blockIdx.x * 64u + 2u * lane;
    uint32_t bad = 0u;
    float sum[2]{};
    // The branch is written as two whole loops so the compiler can specialise
    // each one; a per-group flag inside a single loop would not be hoisted.
    if (dense) {
        for (int g = int(wave); g < G; g += 8) {
            const size_t a = blockIdx.y * size_t(G) + size_t(g);
            bad |= hm_me13::group_work(sum, lane_n, a, g, G, K_live,
                                       body + size_t(g) * stride, smask, act, asc,
                                       false, ss, cs);
        }
    } else {
        for (int g = int(wave); g < G; g += 8) {
            const size_t a = blockIdx.y * size_t(G) + size_t(g);
            bad |= hm_me13::group_work(sum, lane_n, a, g, G, K_live,
                                       body + size_t(g) * stride, smask, act, asc,
                                       true, ss, cs);
        }
    }
    partial[wave][lane] = sum[0];
    partial[wave][lane + 32u] = sum[1];
    __syncthreads();
    bad |= hm_me13::finish(partial, t, blockIdx.x, blockIdx.y, y, unsigned(N));
    if (bad) atomicOr(err_flag, bad);
}

#ifdef __HIPCC__
template __global__ void hm_w2_me13_uniform<224>(const uint8_t*, const uint32_t*,
                                                 const float*, const float*, float*,
                                                 int, int, int, uint32_t, uint32_t*);
#endif