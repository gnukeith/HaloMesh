// D193: packed active-descriptor W2 traversal, A139 HMNL v1 whole-expert fast8.
// One descriptor table per slot/expert/step:
//   DescSlot = 8 x 16 B wave headers (128 B) + packed uint32 masks (<=896 B).
// Wave w owns g = w + 8*k (stable A139 order, k ascending, full g 0..223).
// Header word: count[0:4] dead_asc[5] load_scale_bad[6] dead_act[7]
//              entry_off[8:16] rsvd[17:31]; bitmap bit k; FNV(mask^k); magic.
// Dead groups: weight scale 255 at load, asc power-of-two + 32 act == +-0 at prep.
// Active groups: exact A139 checks/arithmetic; dead-gap +0 canonicalization kept.
#ifndef HM_W2_DESC_HIP
#define HM_W2_DESC_HIP
#ifdef __HIPCC__
#include <hip/hip_runtime.h>
#if defined(__AMDGCN_WAVEFRONT_SIZE__) && __AMDGCN_WAVEFRONT_SIZE__ != 32
#error "hm_w2_desc requires wave32"
#endif
#endif
#if defined(__FAST_MATH__)
#error "hm_w2_desc requires strict IEEE float semantics"
#endif
#include <stdint.h>
#include <stddef.h>

namespace hm_desc {
enum Error : uint32_t { shape = 1, activity = 2, scale = 4, result = 8, desc_err = 16 };

static constexpr uint32_t kWaves = 8u;
static constexpr uint32_t kMaxK = 28u;       // G=224 -> 28 per wave, 5 bits
static constexpr uint32_t kMaxG = 224u;
static constexpr uint32_t kHdrBytes = 128u;
static constexpr uint32_t kSlotBytes = 1024u;
static constexpr uint32_t kMagic = 0x31435344u;  // LE bytes 'D','S','C','1'
static constexpr uint32_t kHashInit = 0x811c9dc5u;
static constexpr uint32_t kHashMul = 16777619u;

struct alignas(16) WaveHdr {
    uint32_t w0;
    uint32_t bitmap;
    uint32_t hash;
    uint32_t magic;
};
struct alignas(128) DescSlot {
    WaveHdr hw[kWaves];
    uint32_t ent[kMaxG];
};
static_assert(sizeof(WaveHdr) == 16, "wave header 16 B");
static_assert(sizeof(DescSlot) == kSlotBytes, "slot table 1024 B");

static __device__ __forceinline__ uint32_t hdr_w0(
    uint32_t cnt, uint32_t off, bool dead_asc, bool load_bad, bool dead_act) {
    return (cnt & 31u) | (uint32_t(dead_asc) << 5u) |
           (uint32_t(load_bad) << 6u) | (uint32_t(dead_act) << 7u) |
           ((off & 0x1ffu) << 8u);
}
static __device__ __forceinline__ uint32_t hsh_step(
    uint32_t h, uint32_t mask, uint32_t k) {
    return (h ^ (mask ^ (k * 0x9e3779b9u))) * kHashMul;
}

// Independent reference A139 early loop kept for the host test's oracle.
// (Same arithmetic/order as A139 stage; host replay only in test.cpp.)

static __device__ __forceinline__ float code(uint32_t c) {
    uint32_t m = c & 7u;
    uint32_t magnitude = m < 2u ? m * 0x3f000000u : (252u + m) << 22u;
    return __builtin_bit_cast(float, magnitude | ((c & 8u) << 28u));
}

// ---------------------------------------------------------------------------
// Consumer: stable g mod 8 wave, full ascending k; one 16 B header load/wave/tile,
// one 4 B mask entry per active group, live asc/scale/act/weight A139 path.
// ---------------------------------------------------------------------------
static __device__ __forceinline__ uint32_t stage(
    float partial[8][64], unsigned t, unsigned tile, size_t slot,
    const uint8_t* lay, const DescSlot* desc, const float* act,
    const float* asc, int N, int G, int K) {
    const unsigned wave = t / 32u, lane = t % 32u;
    const unsigned n = tile * 64u + 2u * lane;
    const size_t ss = size_t((N + 127) / 128 * 128);
    const size_t cs = size_t(((N + 255) / 256) * 128);
    const size_t stride = ss + 32u * cs;
    const uint8_t* body = lay + slot * (size_t(128) + size_t(G) * stride) + 128u;
    const DescSlot* ds = desc + slot;
    uint32_t bad = 0u;
    float sum[2]{};
    if (G > int(kMaxG) || G <= 0) return shape;  // shape check in entry too

    const uint32_t valid_k =
        (uint32_t(G) > wave) ? ((uint32_t(G) - wave + 7u) / 8u) : 0u;
    const uint32_t bm_ok = valid_k >= 32u ? 0xffffffffu : ((1u << valid_k) - 1u);
    const uint32_t max_k =
        valid_k > kMaxK ? kMaxK : valid_k;

    WaveHdr h;
    __builtin_memcpy(&h, &ds->hw[wave], sizeof(h));
    const uint32_t w0 = h.w0;
    const uint32_t cnt = w0 & 31u;
    const uint32_t off = (w0 >> 8u) & 0x1ffu;
    const uint32_t bitmap = h.bitmap;
    const bool dead_asc = ((w0 >> 5u) & 1u) != 0u;
    const bool load_bad = ((w0 >> 6u) & 1u) != 0u;
    const bool dead_act = ((w0 >> 7u) & 1u) != 0u;
    if (dead_asc || load_bad) bad |= scale;
    if (dead_act) bad |= activity;
    if (h.magic != kMagic || (w0 >> 17u) != 0u || cnt > kMaxK ||
        cnt > max_k || (bitmap & ~bm_ok) != 0u ||
        uint32_t(__builtin_popcount(bitmap)) != cnt ||
        off + cnt > uint32_t(G) || off + cnt > kMaxG)
        bad |= desc_err;

    uint32_t rem = bitmap & bm_ok;
    uint32_t hh = kHashInit;
    const uint32_t safe_cnt = cnt > kMaxK ? kMaxK : cnt;
    const uint32_t safe_off = off + safe_cnt <= kMaxG ? off : 0u;
    bool have = false;
    uint32_t prev_k = 0u;
    for (uint32_t i = 0u; i < safe_cnt; ++i) {
        if (rem == 0u) { bad |= desc_err; break; }
        const uint32_t k = uint32_t(__builtin_ctz(rem));
        rem &= rem - 1u;
        const uint32_t mask = ds->ent[safe_off + i];
        hh = hsh_step(hh, mask, k);
        if (mask == 0u) bad |= desc_err;
        const uint32_t g = wave + 8u * k;
        if (g >= uint32_t(G)) { bad |= desc_err; continue; }
        if (!have) {
            have = true;
            // Leading dead groups add +0 to +0: identity.
        } else if (k > prev_k + 1u) {
            sum[0] = __fadd_rn(sum[0], 0.0f);
            sum[1] = __fadd_rn(sum[1], 0.0f);
        }
        prev_k = k;

        const size_t sa = slot * size_t(G) + size_t(g);
        const uint8_t* block = body + size_t(g) * stride;
        uint16_t sc;
        __builtin_memcpy(&sc, __builtin_assume_aligned(block + n, 2), 2);
        if ((sc & 255u) == 255u || (sc >> 8u) == 255u) bad |= scale;
        const float asc_value = asc[sa];
        const uint32_t ab = __builtin_bit_cast(uint32_t, asc_value);
        if (ab == 0u || ab >= 0x7f800000u ||
            ((ab & 0x7fffffu) && (ab & (ab - 1u))))
            bad |= scale;
        const unsigned used = g == uint32_t(G - 1) ? unsigned(K - 32 * int(g)) : 32u;
        const uint32_t used_mask = used == 32u ? 0xffffffffu : ((1u << used) - 1u);
        if (mask & ~used_mask) bad |= activity;

        float p[2][4]{};
        bool preserve_zero = false;
#if defined(__HIPCC__)
#pragma unroll 8
#endif
        for (unsigned j = 0u; j < 32u; ++j) {
            const float x = act[size_t(32u) * sa + size_t(j)];
            const uint32_t mag = __builtin_bit_cast(uint32_t, x) & 0x7fffffffu;
            const bool live = (mask >> j) & 1u;
            if (mag >= 0x7f800000u || (mag && (!live || j >= used))) bad |= activity;
            preserve_zero |= mag != 0u && mag < (25u << 23u);
            if (!live && !preserve_zero) continue;
            const uint8_t b = block[ss + size_t(j) * cs + size_t(n / 2u)];
            const unsigned q = (j >> 1u) & 3u;
            p[0][q] = __fmaf_rn(x, code(b), p[0][q]);
            p[1][q] = __fmaf_rn(x, code(b >> 4u), p[1][q]);
        }
#if defined(__HIPCC__)
#pragma unroll
#endif
        for (unsigned i2 = 0u; i2 < 2u; ++i2) {
            const uint32_t s = (sc >> (8u * i2)) & 255u;
            const float ws =
                __builtin_bit_cast(float, s ? (s << 23u) : 0x00400000u);
            const float v = __fadd_rn(__fadd_rn(p[i2][0], p[i2][1]),
                                      __fadd_rn(p[i2][2], p[i2][3]));
            sum[i2] = __fadd_rn(sum[i2], __fmul_rn(__fmul_rn(v, asc_value), ws));
        }
    }
    if (rem != 0u) bad |= desc_err;
    if (have && prev_k + 1u < valid_k) {
        // A139 adds +0 for every trailing dead group (one add canonicalizes -0).
        sum[0] = __fadd_rn(sum[0], 0.0f);
        sum[1] = __fadd_rn(sum[1], 0.0f);
    }
    if (hh != h.hash) bad |= desc_err;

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
    const float z = __fadd_rn(__fadd_rn(v[0], v[2]), __fadd_rn(v[1], v[3]));
    if ((__builtin_bit_cast(uint32_t, z) & 0x7fffffffu) >= 0x7f800000u)
        return result;
    y[slot * size_t(N) + size_t(n)] = z;
    return 0u;
}

}  // namespace hm_desc

template <int G_MAX>
__global__ void hm_w2_desc_fast8(const uint8_t* lay, const hm_desc::DescSlot* desc,
                                 const float* act, const float* asc, float* y,
                                 int N, int G, int K_live, uint32_t* err_flag) {
    static_assert(G_MAX > 0 && G_MAX <= int(hm_desc::kMaxG));
    if (N <= 0 || N > 1000000 || G <= 0 || G > G_MAX ||
        K_live <= (G - 1) * 32 || K_live > G * 32 ||
        blockDim.x != 256u || blockDim.y != 1u || blockDim.z != 1u ||
        gridDim.x != unsigned((N + 63) / 64) || gridDim.y == 0u ||
        gridDim.z != 1u || desc == nullptr) {
        atomicOr(err_flag, uint32_t(hm_desc::shape));
        return;
    }
    __shared__ float partial[8][64];
    uint32_t bad = hm_desc::stage(partial, threadIdx.x, blockIdx.x, blockIdx.y,
                                  lay, desc, act, asc, N, G, K_live);
    __syncthreads();
    bad |= hm_desc::finish(partial, threadIdx.x, blockIdx.x, blockIdx.y,
                           y, unsigned(N));
    if (bad) atomicOr(err_flag, bad);
}

#ifdef __HIPCC__
template __global__ void hm_w2_desc_fast8<224>(const uint8_t*, const hm_desc::DescSlot*,
                                               const float*, const float*, float*, int,
                                               int, int, uint32_t*);
#endif

// ---------------------------------------------------------------------------
// Host prep (mirrors device kernel below) + exact preflight validator.
// ---------------------------------------------------------------------------
#ifndef __HIPCC__
#include <string.h>
namespace hm_desc {
static __device__ __forceinline__ bool asc_ok(float v) {
    uint32_t u = __builtin_bit_cast(uint32_t, v);
    return u != 0u && u < 0x7f800000u &&
           ((u & 0x7fffffu) == 0u || (u & (u - 1u)) == 0u);
}
struct PrepCounts {
    uint32_t mask_words = 0, dead = 0, active = 0;
    uint32_t dead_asc_heads = 0, dead_act_words = 0;
    uint32_t scratch_w = 0, scratch_r = 0, table_w = 0, hash_steps = 0;
};
static inline bool zero_act(const float* a32) {
    for (unsigned j = 0u; j < 32u; ++j) {
        uint32_t u;
        memcpy(&u, &a32[j], 4);
        if ((u & 0x7fffffffu) != 0u) return false;  // A139 activity: nonzero or nonfinite
    }
    return true;
}
// Prep one slot. raw_masks[G], act[slot*G*32], asc[slot*G]; G<=224.
static inline PrepCounts prep_slot_host(const uint32_t* raw_masks, const float* act,
                                        const float* asc, uint32_t slot, uint32_t G,
                                        bool load_scale_bad, DescSlot& out) {
    PrepCounts c;
    uint32_t wm[8][kMaxK]{};
    uint32_t bm[8]{};
    bool dasc_bad[8]{}, dact_bad[8]{};
    const uint32_t maxk = (G + 7u) / 8u;
    for (uint32_t g = 0u; g < G; ++g) {
        const uint32_t m = raw_masks[g];
        const uint32_t w = g & 7u, k = g >> 3u;
        c.mask_words++;
        if (m != 0u) {
            if (k < kMaxK) { wm[w][k] = m; bm[w] |= (1u << k); }
            c.active++;
            c.scratch_w++;
        } else {
            c.dead++;
            const uint32_t sa = slot * G + g;
            c.dead_asc_heads++;
            if (!asc_ok(asc[sa])) dasc_bad[w] = true;
            c.dead_act_words += 32u;
            if (!zero_act(act + size_t(sa) * 32u)) dact_bad[w] = true;
        }
    }
    uint32_t off = 0u;
    for (uint32_t w = 0u; w < 8u; ++w) {
        const uint32_t cnt = uint32_t(__builtin_popcount(bm[w]));
        uint32_t h = kHashInit;
        uint32_t out_i = 0u;
        for (uint32_t k = 0u; k < maxk && k < kMaxK; ++k) {
            if (!((bm[w] >> k) & 1u)) continue;
            const uint32_t m = wm[w][k];
            out.ent[off + out_i] = m;
            c.scratch_r++;
            c.table_w++;
            h = (h ^ (m ^ (k * 0x9e3779b9u))) * 16777619u;
            c.hash_steps++;
            out_i++;
        }
        out.hw[w].w0 = (cnt & 31u) | (uint32_t(dasc_bad[w]) << 5u) |
                       (uint32_t(load_scale_bad) << 6u) |
                       (uint32_t(dact_bad[w]) << 7u) | ((off & 0x1ffu) << 8u);
        out.hw[w].bitmap = bm[w];
        out.hw[w].hash = h;
        out.hw[w].magic = kMagic;
        off += cnt;
    }
    c.table_w += 8u;  // headers
    return c;
}

// Load-time inactive/active weight-scale 255 validation: one contiguous N-byte
// range per group (standalone scan 344,064 B/record; fuse into D189 force/body scan=0 extra).
static inline bool record_scale_bad(const uint8_t* rec, uint32_t N, uint32_t G) {
    const uint64_t ss = ((uint64_t)N + 127u) / 128u * 128u;
    const uint64_t cs = ((uint64_t)N + 255u) / 256u * 128u;
    const uint64_t stride = ss + 32u * cs;
    for (uint32_t g = 0u; g < G; ++g) {
        const uint8_t* blk = rec + 128u + uint64_t(g) * stride;
        for (uint32_t r = 0u; r < N; ++r)
            if (blk[r] == 255u) return true;
    }
    return false;
}

// Exact preflight: table must equal freshly prepared header/entries for live masks
// (ignores only dead-flag-independent? compares every field: stale mask/g/bitmap/
// offset/duplicate/alias/count/hash all rejected). Returns 0 ok or desc bit.
static inline uint32_t validate_desc_exact(const DescSlot& d, const uint32_t* raw_masks,
                                           const float* act, const float* asc,
                                           uint32_t slot, uint32_t G,
                                           bool load_scale_bad) {
    DescSlot want;
    prep_slot_host(raw_masks, act, asc, slot, G, load_scale_bad, want);
    uint32_t bad = 0u;
    // Compare headers field-wise, and only written entries.
    for (uint32_t w = 0u; w < 8u; ++w) {
        if (d.hw[w].w0 != want.hw[w].w0 || d.hw[w].bitmap != want.hw[w].bitmap ||
            d.hw[w].hash != want.hw[w].hash || d.hw[w].magic != want.hw[w].magic)
            bad |= desc_err;
        for (uint32_t i = 0u; i < 28u; ++i) {
            const uint32_t goff = (want.hw[w].w0 >> 8u) & 0x1ffu;
            const uint32_t gcnt = want.hw[w].w0 & 31u;
            if (i < gcnt && goff + i < kMaxG &&
                d.ent[goff + i] != want.ent[goff + i])
                bad |= desc_err;
        }
    }
    return bad;
}
}  // namespace hm_desc
#endif

// ---------------------------------------------------------------------------
// Device prep kernel (1 warp per slot): coalesced 32-mask chunks, ballot rank,
// dead-group 128 B act row checks by full warp. Same bytes as host prep.
// ---------------------------------------------------------------------------
#ifdef __HIPCC__
namespace hm_desc {
__device__ __forceinline__ void prep_slot_dev(const uint32_t* raw_masks,
                                              const float* act, const float* asc,
                                              uint32_t slot, uint32_t G,
                                              bool load_scale_bad, DescSlot* out,
                                              uint32_t* err_flag) {
    const uint32_t lane = threadIdx.x & 31u;
    __shared__ uint32_t wm[8][kMaxK];
    __shared__ uint32_t bm[8];
    __shared__ uint8_t dasc_bad[8], dact_bad[8];
    if (lane < 8u) { bm[lane] = 0u; dasc_bad[lane] = 0u; dact_bad[lane] = 0u; }
    __syncthreads();
    const uint32_t maxk = (G + 7u) / 8u;
    for (uint32_t c = 0u; c * 32u < G; ++c) {
        const uint32_t g = c * 32u + lane;
        const bool inrange = g < G;
        const uint32_t m = inrange ? raw_masks[slot * G + g] : 0u;
        const bool active = inrange && m != 0u;
        if (active) {
            const uint32_t w = g & 7u, k = g >> 3u;
            if (k < kMaxK) {
                wm[w][k] = m;
                atomicOr(&bm[w], 1u << k);
            }
        }
        uint32_t dead = __ballot_sync(0xffffffffu, inrange && !active);
        while (dead) {
            const uint32_t dl = uint32_t(__builtin_ctz(dead));
            dead &= dead - 1u;
            const uint32_t gd = c * 32u + dl;
            const uint32_t w = gd & 7u;
            if (lane == 0u) {
                if (!asc_ok(asc[slot * G + gd])) dasc_bad[w] = 1u;
            }
            const uint32_t u = __builtin_bit_cast(
                uint32_t, act[(slot * G + gd) * 32u + lane]) & 0x7fffffffu;
            if (__ballot_sync(0xffffffffu, u != 0u)) {
                if (lane == 0u) dact_bad[w] = 1u;
            }
        }
    }
    __syncthreads();
    DescSlot* d = out + slot;
    if (lane == 0u) {
        uint32_t off = 0u;
        for (uint32_t w = 0u; w < 8u; ++w) {
            const uint32_t b = bm[w];
            const uint32_t cnt = uint32_t(__builtin_popcount(b));
            uint32_t h = kHashInit, i = 0u;
            for (uint32_t k = 0u; k < maxk && k < kMaxK; ++k) {
                if (!((b >> k) & 1u)) continue;
                const uint32_t m = wm[w][k];
                d->ent[off + i++] = m;
                h = (h ^ (m ^ (k * 0x9e3779b9u))) * 16777619u;
            }
            d->hw[w].w0 = (cnt & 31u) | (uint32_t(dasc_bad[w]) << 5u) |
                          (uint32_t(load_scale_bad) << 6u) |
                          (uint32_t(dact_bad[w]) << 7u) | ((off & 0x1ffu) << 8u);
            d->hw[w].bitmap = b;
            d->hw[w].hash = h;
            d->hw[w].magic = kMagic;
            off += cnt;
        }
    }
    (void)err_flag;
}
}  // namespace hm_desc

template <int G_MAX>
__global__ void hm_w2_desc_prep(const uint32_t* raw_masks, const float* act,
                                const float* asc, hm_desc::DescSlot* out, int G,
                                uint32_t load_scale_bad, uint32_t* err_flag) {
    if (G <= 0 || G > G_MAX || blockDim.x != 32u || gridDim.x == 0u) {
        atomicOr(err_flag, uint32_t(hm_desc::shape));
        return;
    }
    hm_desc::prep_slot_dev(raw_masks, act, asc, blockIdx.x, uint32_t(G),
                           load_scale_bad != 0u, out, err_flag);
}
template __global__ void hm_w2_desc_prep<224>(const uint32_t*, const float*,
                                              const float*, hm_desc::DescSlot*, int,
                                              uint32_t, uint32_t*);

inline hipError_t hm_w2_desc_launch(const uint8_t* lay, const hm_desc::DescSlot* desc,
                                    const float* act, const float* asc, float* y,
                                    int N, int G, int K_live, uint32_t U_slots,
                                    uint32_t* err_flag, hipStream_t stream = nullptr) {
    if (N <= 0 || N > 1000000 || G <= 0 || G > 224 || K_live <= (G - 1) * 32 ||
        K_live > G * 32 || U_slots == 0u || lay == nullptr || desc == nullptr ||
        act == nullptr || asc == nullptr || y == nullptr || err_flag == nullptr)
        return hipErrorInvalidValue;
    const dim3 grid((N + 63) / 64, U_slots, 1u), block(256u, 1u, 1u);
    hipLaunchKernelGGL(hm_w2_desc_fast8<224>, grid, block, 0, stream, lay, desc,
                       act, asc, y, N, G, K_live, err_flag);
    return hipGetLastError();
}
inline hipError_t hm_w2_desc_prep_launch(const uint32_t* raw_masks, const float* act,
                                         const float* asc, hm_desc::DescSlot* out,
                                         int G, uint32_t U_slots, uint32_t load_bad,
                                         uint32_t* err_flag,
                                         hipStream_t stream = nullptr) {
    if (G <= 0 || G > 224 || U_slots == 0u || raw_masks == nullptr || act == nullptr ||
        asc == nullptr || out == nullptr || err_flag == nullptr)
        return hipErrorInvalidValue;
    const dim3 grid(U_slots, 1u, 1u), block(32u, 1u, 1u);
    hipLaunchKernelGGL(hm_w2_desc_prep<224>, grid, block, 0, stream, raw_masks, act,
                       asc, out, G, load_bad, err_flag);
    return hipGetLastError();
}
#endif
#endif
