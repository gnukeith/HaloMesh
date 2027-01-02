// Standalone gfx1151 microbenchmark and 0-ULP parity gate for the dense
// index_tile<16, false, true, 1> (hm_index_iu8_with_maxima) optimization.
// Build (on the build/device host):
//   hipcc --offload-arch=gfx1151 -std=c++20 -O3 -DNDEBUG index_tile16_v2_bench.hip -o index_tile16_v2_bench
#ifdef IDX16_HOST_MOCK_ONLY
#include "mock_hip/hip/hip_runtime.h"
#else
#include <hip/hip_runtime.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <string>
#include <vector>

namespace idx16_bench {

using u32 = uint32_t;
using u64 = uint64_t;

enum : uint32_t {
    HM_CONTEXT_MAX = 1048576,
    HM_PAGE_TOKENS = 128,
    HM_PAGE_ROWS = 320,
    HM_LATENT_BYTES = 288,
    HM_KEY_BYTES = 68,
    HM_PAGE_KEY_OFFSET = 92160,
    HM_KV_PAGE_BYTES = 113920,
    HM_TOP_BLOCKS = 2048,
    HM_CANDIDATE_KEYS = 8 * HM_TOP_BLOCKS,
    HM_SOURCE_2 = 0,
    HM_SOURCE_8 = 1,
    HM_SOURCE_14 = 2,
    HM_SOURCE_20 = 3,
    HM_OK = 0,
    HM_INVALID_ARGUMENT = 1,
    HM_HIP_ERROR = 2,
    HM_NONFINITE = 3,
};

struct hm_kv_pages {
    uint8_t *data;
    const uint32_t *table;
    uint32_t table_stride, page_count, source;
};

struct hm_index {
    const uint8_t *q, *keys;
    const float *weights;
    const uint32_t *lengths;
    const uint8_t *candidates;
    float *logits;
    uint32_t m, n;
    hm_kv_pages pages;
    const uint32_t *candidate_ids;
};

struct PageRow {
    size_t latent, key;
};

using Bytes = int __attribute__((ext_vector_type(4)));
using Dot = int __attribute__((ext_vector_type(8)));

__host__ __device__ __forceinline__ u32 bitcast_u32(float x) {
    return __builtin_bit_cast(u32, x);
}
__host__ __device__ __forceinline__ float bitcast_f32(u32 u) {
    return __builtin_bit_cast(float, u);
}
__host__ __device__ __forceinline__ u32 perm(u32 hi, u32 lo, u32 mask) {
#ifdef __HIP_DEVICE_COMPILE__
    return __builtin_amdgcn_perm(hi, lo, mask);
#else
    u32 out = 0;
    for (int j = 0; j < 32; j += 8) {
        u32 i = (mask >> j) & 255u;
        if (i < 8u) out |= (((i < 4u ? lo : hi) >> (8u * (i % 4u))) & 255u) << j;
    }
    return out;
#endif
}
__host__ __device__ __forceinline__ u32 index_bytes(u32 x) {
    u32 pair = (x & 255u) | ((x & 0xff00u) << 8);
    u32 c = (pair & 0x000f000fu) | ((pair & 0x00f000f0u) << 4);
    u32 mag = c & 0x07070707u;
    u32 sign = perm(0, 0xff00, (c >> 3) & 0x01010101u);
    u32 pos = perm(0x0c080604, 0x03020100, mag);
    u32 neg = perm(0xf4f8fafc, 0xfdfeff00, mag);
    return (pos & ~sign) | (neg & sign);
}
__host__ __device__ __forceinline__ float scale(u32 s) {
    if (s == 255u) return bitcast_f32(0x7fc00000u);
    return bitcast_f32(s ? (s << 23) : 0x00400000u);
}
__host__ __device__ __forceinline__ u32 score_width(unsigned n, bool compact) {
    return compact && n > HM_CANDIDATE_KEYS ? unsigned(HM_CANDIDATE_KEYS) : n;
}
__host__ __device__ __forceinline__ unsigned position(const unsigned *blocks, unsigned i) {
    if (!blocks) return i;
    unsigned b = blocks[i / 8];
    return b < HM_CONTEXT_MAX / 8 ? b * 8 + i % 8 : UINT32_MAX;
}
__host__ __device__ __forceinline__ u32 score_key(float x) {
    u32 u = bitcast_u32(x), mag = u & 0x7fffffffu;
    if (u == 0xff800000u) return 0;
    if (mag >= 0x7f800000u) return UINT32_MAX;
    if (!mag) return 0x80000000u;
    return u >> 31 ? ~u : u ^ 0x80000000u;
}
__host__ __device__ __forceinline__ u32 emitted_key(u32 high, u32 block, u32 len) {
    return len && block == (len - 1) / 8 ? UINT32_MAX : high;
}
__host__ __device__ __forceinline__ u32 ratio(hm_kv_pages p) {
    return p.source == HM_SOURCE_20 ? 1u : 2u;
}
__host__ __device__ __forceinline__ bool locate(hm_kv_pages p, unsigned r, unsigned group,
                                                PageRow &out) {
    unsigned rows = HM_PAGE_TOKENS / ratio(p);
    unsigned logical = group / rows;
    if (logical >= p.table_stride || logical >= HM_CONTEXT_MAX / HM_PAGE_TOKENS) return false;
    unsigned page = p.table[size_t(r) * p.table_stride + logical];
    if (page >= p.page_count) return false;
    unsigned i = 64 * p.source + group % rows;
    size_t base = size_t(page) * HM_KV_PAGE_BYTES;
    out = {base + i * HM_LATENT_BYTES, base + HM_PAGE_KEY_OFFSET + i * HM_KEY_BYTES};
    return true;
}
template <class T> __device__ __forceinline__ T load(const void *p) {
    T v;
    __builtin_memcpy(&v, __builtin_assume_aligned(p, alignof(T)), sizeof(v));
    return v;
}
__device__ __forceinline__ Bytes fragment(const uint8_t *p) {
    Bytes result;
#pragma unroll
    for (int i = 0; i < 4; i++) result[i] = index_bytes(load<uint16_t>(p + 2 * i));
    return result;
}
__device__ __forceinline__ void sync_lds() {
    __work_group_barrier(__CLK_LOCAL_MEM_FENCE);
}
__device__ __forceinline__ void load_query_raw(const hm_index &p, unsigned row, bool valid,
                                               unsigned h, unsigned j, uint32_t qr[2],
                                               uint32_t &sc, float &wt) {
    if (!valid) {
        qr[0] = qr[1] = sc = 0;
        wt = 0.0f;
        return;
    }
    const uint8_t *q = p.q + (row * 32 + h) * HM_KEY_BYTES;
    qr[0] = uint32_t(load<uint16_t>(q + j * 8)) |
            (uint32_t(load<uint16_t>(q + j * 8 + 2)) << 16);
    qr[1] = uint32_t(load<uint16_t>(q + j * 8 + 4)) |
            (uint32_t(load<uint16_t>(q + j * 8 + 6)) << 16);
    sc = j < 4 ? load<uint8_t>(q + 64 + j) : 0u;
    wt = j == 0 ? p.weights[row * 32 + h] : 0.0f;
}
__device__ inline void reject(uint32_t *err, uint32_t code = HM_NONFINITE) {
    atomicCAS(err, 0u, code);
}

constexpr unsigned perm_lo = 0x76543210, perm_hi = 0xfedcba98;
constexpr unsigned swizzle_xor(unsigned mask) { return 31 | (mask << 10); }
constexpr unsigned quad_xor(unsigned mask) { return mask == 2 ? 0x4e : 0xb1; }
template <unsigned Mask, class T> __device__ __forceinline__ T exchange(T v) {
    static_assert(Mask == 1 || Mask == 2 || Mask == 4 || Mask == 8 || Mask == 16);
    auto u = __builtin_bit_cast(unsigned, v);
    if constexpr (Mask == 16)
        u = __builtin_amdgcn_permlanex16(0, u, perm_lo, perm_hi, false, true);
    else if constexpr (Mask >= 4)
        u = __builtin_amdgcn_ds_swizzle(u, swizzle_xor(Mask));
    else
        u = __builtin_amdgcn_update_dpp(0, u, quad_xor(Mask), 15, 15, true);
    return __builtin_bit_cast(T, u);
}

#ifndef IDX16_BENCH_NO_DEVICE
namespace arm_a {
// Verbatim legacy index_tile<16, false, true, 1> reference.
template <unsigned Rows, bool Compact, bool Emit, unsigned MinWaves>
__global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(MinWaves)))
void index_tile(hm_index p, auto... outputs) {
    static_assert(sizeof...(outputs) == (Compact && Rows == 16 ? 1 : 2));
    unsigned *targets[]{outputs...};
    unsigned *err = targets[sizeof...(outputs) - 1];
    static_assert(!Compact || !Emit);
    constexpr unsigned chunks = Compact ? 8 : 1, span = 64 / chunks;
    unsigned width = score_width(p.n, Compact);
    unsigned t = threadIdx.x, lane = t % 16, half = t / 16 % 2, group = t / 32 % 2;
    unsigned first = blockIdx.y * Rows, start = blockIdx.x * 64, rows = min(Rows, p.m - first);
    unsigned col = t / 64 * 16 + lane;
    __shared__ const uint8_t *base[Rows * chunks];
    __shared__ unsigned lengths[Rows * chunks];
    __shared__ Bytes key[8][64], query[2][8][32];
    __shared__ float ks[4][64], qs[2][4][32], weights[2][32], partial[2][Rows][64];
    if (t < rows * chunks) {
        unsigned row = first + t / chunks, len = p.lengths[row];
        if (len > p.n && !start) reject(err, HM_INVALID_ARGUMENT);
        unsigned pos = start;
        if constexpr (Compact) {
            auto *ids = p.candidate_ids + size_t(row) * HM_TOP_BLOCKS;
            unsigned i = start + t % chunks * span;
            pos = i < width ? position(ids, i) : UINT32_MAX;
            if (i < width) {
                unsigned b = ids[i / 8];
                if (b != UINT32_MAX && (b >= (len + 7) / 8 || (i && ids[i / 8 - 1] >= b)))
                    reject(err, HM_INVALID_ARGUMENT);
            }
        }
        len = min(len, p.n);
        lengths[t] = pos < len ? min(span, len - pos) : 0;
        const uint8_t *ptr = nullptr;
        if (lengths[t]) {
            if (p.keys)
                ptr = p.keys + size_t(pos) * HM_KEY_BYTES;
            else {
                PageRow page;
                if (locate(p.pages, row, pos, page))
                    ptr = p.pages.data + page.key;
                else {
                    reject(err, HM_INVALID_ARGUMENT);
                    lengths[t] = 0;
                }
            }
        }
        base[t] = ptr;
    }
    sync_lds();
    const uint8_t *cached = nullptr;
    unsigned slot = 0, cached_len = 0;
#pragma unroll 1
    for (unsigned r = 0; r < rows; ++r) {
        // Compact IDs are sorted and padded at the end. Compare physical
        // addresses per eight keys, since page maps can also vary by row.
        if (!base[r * chunks]) continue;
        unsigned k = t / 4, b = t % 4, chunk = r * chunks + k / span;
        auto *src = base[chunk];
        unsigned count = Compact ? lengths[chunk] : min(span, p.n - start);
        if constexpr (Compact) {
            if (r) sync_lds();
        }
        if (!src || src != cached || count > cached_len) {
            if constexpr (!Compact)
                if (cached) sync_lds();
            if (k % span < count) {
                auto *v = src + k % span * HM_KEY_BYTES;
                key[2 * b][k] = fragment(v + b * 16);
                key[2 * b + 1][k] = fragment(v + b * 16 + 8);
                ks[b][k] = scale(v[64 + b]);
            } else {
                key[2 * b][k] = key[2 * b + 1][k] = {};
                ks[b][k] = 0;
            }
            cached = src;
            cached_len = count;
        }
        unsigned h = t % 32, j = t / 32;
        auto *q = p.q + ((first + r) * 32 + h) * HM_KEY_BYTES;
        query[slot][j][h] = fragment(q + j * 8);
        if (j < 4) qs[slot][j][h] = scale(q[64 + j]);
        if (!j) weights[slot][h] = p.weights[(first + r) * 32 + h];
        sync_lds();
        unsigned head = group * 16;
        float sum[8]{};
#pragma unroll
        for (unsigned b = 0; b < 4; ++b) {
            Dot d{};
#pragma unroll
            for (unsigned f = 2 * b; f < 2 * b + 2; ++f)
                d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                    true, query[slot][f][head + lane], true, key[f][col], d, false);
#pragma unroll
            for (unsigned i = 0; i < 8; ++i)
                sum[i] += float(d[i]) * .25f * qs[slot][b][head + 2 * i + half] * ks[b][col];
        }
        float total = 0;
        bool invalid = false;
#pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
            invalid |= !isfinite(sum[i]);
            total += fmaxf(sum[i], 0.f) * weights[slot][head + 2 * i + half];
        }
        if (invalid && col % span < lengths[r * chunks + col / span]) reject(err);
        if constexpr (Compact && Rows == 16)
            total += __shfl_xor(total, 16, 32);
        else
            total += exchange<16>(total);
        if (!half) partial[group][r][col] = total;
        slot ^= 1;
    }
    sync_lds();
    for (unsigned r = t / 64; r < rows; r += 4) {
        unsigned pos = start + t % 64;
        if constexpr (Compact && Rows == 16)
            if (pos >= width) continue;
        float total = -INFINITY;
        if (pos < width && base[r * chunks] && t % span < lengths[r * chunks + t % 64 / span]) {
            total = partial[1][r][t % 64] + partial[0][r][t % 64];
            if (!isfinite(total)) reject(err);
        }
        if (pos < width) p.logits[size_t(first + r) * width + pos] = total;
        if constexpr (Emit) {
            // All eight lanes participate even on the last short block.
            unsigned high = score_key(total);
            high = max(high, exchange<4>(high));
            high = max(high, exchange<2>(high));
            high = max(high, exchange<1>(high));
            if (!(pos % 8) && pos < width) {
                unsigned len = min(p.lengths[first + r], p.n);
                targets[0][size_t(first + r) * ((width + 7) / 8) + pos / 8] =
                    emitted_key(high, pos / 8, len);
            }
        }
    }
}
} // namespace arm_a

namespace arm_b {
// Optimized index_tile_v2<16, false, true, 1>.
template <unsigned Rows, bool Compact, bool Emit, unsigned MinWaves>
__global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(MinWaves)))
void index_tile_v2(hm_index p, auto... outputs) {
    static_assert(Rows == 16 && !Compact);
    static_assert(sizeof...(outputs) == 2);
    unsigned *targets[]{outputs...};
    unsigned *err = targets[sizeof...(outputs) - 1];
    unsigned width = p.n;
    unsigned t = threadIdx.x, lane = t % 16, half = t / 16 % 2, group = t / 32 % 2;
    unsigned first = blockIdx.y * 16, start = blockIdx.x * 64, rows = min(16u, p.m - first);
    unsigned col = t / 64 * 16 + lane;
    unsigned h = t % 32, j = t / 32, k = t / 4, b = t % 4;
    unsigned qg = h / 16, qhalf = h % 2, qi = (h % 16) / 2;
    __shared__ const uint8_t *base[16];
    __shared__ unsigned lengths[16];
    __shared__ Bytes key[8][64], query[2][8][32];
    __shared__ float ks[4][64];
    __shared__ __align__(16) float qs[2][4][2][2][8];
    __shared__ __align__(16) float weights[2][2][2][8];
    __shared__ float partial[2][64];
    if (t < rows) {
        unsigned row = first + t, len = p.lengths[row];
        if (len > p.n && !start) reject(err, HM_INVALID_ARGUMENT);
        len = min(len, p.n);
        lengths[t] = start < len ? min(64u, len - start) : 0;
        const uint8_t *ptr = nullptr;
        if (lengths[t]) {
            if (p.keys)
                ptr = p.keys + size_t(start) * HM_KEY_BYTES;
            else {
                PageRow page;
                if (locate(p.pages, row, start, page))
                    ptr = p.pages.data + page.key;
                else {
                    reject(err, HM_INVALID_ARGUMENT);
                    lengths[t] = 0;
                }
            }
        }
        base[t] = ptr;
    }
    sync_lds();
    // Inactive rows skip all query and key reads but still emit their masked
    // logits and maxima.
    if (group == 1 && !half) {
        unsigned pos = start + col;
        for (unsigned r = 0; r < rows; ++r) {
            if (base[r] || pos >= width) continue;
            p.logits[size_t(first + r) * width + pos] = -INFINITY;
            if constexpr (Emit) {
                if (!(col % 8)) {
                    unsigned len = min(p.lengths[first + r], p.n);
                    targets[0][size_t(first + r) * ((width + 7) / 8) + pos / 8] =
                        emitted_key(0, pos / 8, len);
                }
            }
        }
    }
    unsigned r = 0;
    while (r < rows && !base[r]) ++r;
    if (r < rows) {
        const uint8_t *cached = base[r];
        unsigned cached_len = min(64u, p.n - start);
        if (k < cached_len) {
            auto *v = base[r] + k * HM_KEY_BYTES;
            key[2 * b][k] = fragment(v + b * 16);
            key[2 * b + 1][k] = fragment(v + b * 16 + 8);
            ks[b][k] = scale(v[64 + b]);
        } else {
            key[2 * b][k] = key[2 * b + 1][k] = {};
            ks[b][k] = 0;
        }
        auto *q = p.q + ((first + r) * 32 + h) * HM_KEY_BYTES;
        query[0][j][h] = fragment(q + j * 8);
        if (j < 4) qs[0][j][qg][qhalf][qi] = scale(q[64 + j]) * 0.25f;
        if (!j) weights[0][qg][qhalf][qi] = p.weights[(first + r) * 32 + h];
        sync_lds();
        Bytes key_reg[8];
        float ks_reg[4];
#pragma unroll
        for (unsigned f = 0; f < 8; ++f) key_reg[f] = key[f][col];
#pragma unroll
        for (unsigned kb = 0; kb < 4; ++kb) ks_reg[kb] = ks[kb][col];
        unsigned slot = 0;
        for (;;) {
            unsigned r_next = r + 1;
            while (r_next < rows && !base[r_next]) ++r_next;
            uint32_t qr0 = 0, qr1 = 0, qr2 = 0, qr3 = 0, qs_raw = 0;
            float w_raw = 0;
            if (r_next < rows) {
                auto *q_next = p.q + ((first + r_next) * 32 + h) * HM_KEY_BYTES;
                qr0 = load<uint16_t>(q_next + j * 8);
                qr1 = load<uint16_t>(q_next + j * 8 + 2);
                qr2 = load<uint16_t>(q_next + j * 8 + 4);
                qr3 = load<uint16_t>(q_next + j * 8 + 6);
                if (j < 4) qs_raw = load<uint8_t>(q_next + 64 + j);
                if (!j) w_raw = p.weights[(first + r_next) * 32 + h];
            }
            unsigned head = group * 16;
            float sum[8]{};
#pragma unroll
            for (unsigned g = 0; g < 4; ++g) {
                Dot d{};
#pragma unroll
                for (unsigned f = 2 * g; f < 2 * g + 2; ++f)
                    d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                        true, query[slot][f][head + lane], true, key_reg[f], d, false);
                float ksb = ks_reg[g];
                float4 qlo = load<float4>(&qs[slot][g][group][half][0]);
                sum[0] += float(d[0]) * qlo.x * ksb;
                sum[1] += float(d[1]) * qlo.y * ksb;
                sum[2] += float(d[2]) * qlo.z * ksb;
                sum[3] += float(d[3]) * qlo.w * ksb;
                float4 qhi = load<float4>(&qs[slot][g][group][half][4]);
                sum[4] += float(d[4]) * qhi.x * ksb;
                sum[5] += float(d[5]) * qhi.y * ksb;
                sum[6] += float(d[6]) * qhi.z * ksb;
                sum[7] += float(d[7]) * qhi.w * ksb;
            }
            float total = 0;
            bool invalid = false;
            float4 wlo = load<float4>(&weights[slot][group][half][0]);
            invalid |= !isfinite(sum[0]);
            total += fmaxf(sum[0], 0.f) * wlo.x;
            invalid |= !isfinite(sum[1]);
            total += fmaxf(sum[1], 0.f) * wlo.y;
            invalid |= !isfinite(sum[2]);
            total += fmaxf(sum[2], 0.f) * wlo.z;
            invalid |= !isfinite(sum[3]);
            total += fmaxf(sum[3], 0.f) * wlo.w;
            float4 whi = load<float4>(&weights[slot][group][half][4]);
            invalid |= !isfinite(sum[4]);
            total += fmaxf(sum[4], 0.f) * whi.x;
            invalid |= !isfinite(sum[5]);
            total += fmaxf(sum[5], 0.f) * whi.y;
            invalid |= !isfinite(sum[6]);
            total += fmaxf(sum[6], 0.f) * whi.z;
            invalid |= !isfinite(sum[7]);
            total += fmaxf(sum[7], 0.f) * whi.w;
            if (invalid && col < lengths[r]) reject(err);
            total += exchange<16>(total);
            if (!half && group == 0) partial[slot][col] = total;
            if (r_next < rows) {
                Bytes packed;
                packed[0] = index_bytes(qr0);
                packed[1] = index_bytes(qr1);
                packed[2] = index_bytes(qr2);
                packed[3] = index_bytes(qr3);
                query[slot ^ 1][j][h] = packed;
                if (j < 4) qs[slot ^ 1][j][qg][qhalf][qi] = scale(qs_raw) * 0.25f;
                if (!j) weights[slot ^ 1][qg][qhalf][qi] = w_raw;
            }
            sync_lds();
            if (group == 1 && !half) {
                unsigned pos = start + col;
                float out = -INFINITY;
                if (pos < width && col < lengths[r]) {
                    out = total + partial[slot][col];
                    if (!isfinite(out)) reject(err);
                }
                if (pos < width) p.logits[size_t(first + r) * width + pos] = out;
                if constexpr (Emit) {
                    unsigned high = score_key(out);
                    high = max(high, exchange<4>(high));
                    high = max(high, exchange<2>(high));
                    high = max(high, exchange<1>(high));
                    if (!(col % 8) && pos < width) {
                        unsigned len = min(p.lengths[first + r], p.n);
                        targets[0][size_t(first + r) * ((width + 7) / 8) + pos / 8] =
                            emitted_key(high, pos / 8, len);
                    }
                }
            }
            if (r_next >= rows) break;
            auto *src = base[r_next];
            unsigned count = min(64u, p.n - start);
            if (src != cached || count > cached_len) {
                if (k < count) {
                    auto *v = src + k * HM_KEY_BYTES;
                    key[2 * b][k] = fragment(v + b * 16);
                    key[2 * b + 1][k] = fragment(v + b * 16 + 8);
                    ks[b][k] = scale(v[64 + b]);
                } else {
                    key[2 * b][k] = key[2 * b + 1][k] = {};
                    ks[b][k] = 0;
                }
                cached = src;
                cached_len = count;
                sync_lds();
#pragma unroll
                for (unsigned f = 0; f < 8; ++f) key_reg[f] = key[f][col];
#pragma unroll
                for (unsigned kb = 0; kb < 4; ++kb) ks_reg[kb] = ks[kb][col];
            }
            slot ^= 1;
            r = r_next;
        }
    }
}
} // namespace arm_b

namespace arm_c {
__device__ __forceinline__ void reload_keys(const uint8_t *src, unsigned cnt,
                                            unsigned col_in_sub, Bytes key_reg[8],
                                            float ks_reg[4]) {
    if (src && col_in_sub < cnt) {
        const uint8_t *v = src + size_t(col_in_sub) * HM_KEY_BYTES;
#pragma unroll
        for (unsigned f = 0; f < 8; ++f) key_reg[f] = fragment(v + f * 8);
#pragma unroll
        for (unsigned b = 0; b < 4; ++b) ks_reg[b] = scale(v[64 + b]);
    } else {
#pragma unroll
        for (unsigned f = 0; f < 8; ++f) key_reg[f] = Bytes{};
#pragma unroll
        for (unsigned b = 0; b < 4; ++b) ks_reg[b] = 0.0f;
    }
}

template <bool Emit>
__global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(1)))
void index_tile_v3(hm_index p, unsigned *maxima, unsigned *err) {
    unsigned width = p.n;
    unsigned t = threadIdx.x;
    unsigned wave = t >> 5, lane = t & 15, half = (t >> 4) & 1, h = t & 31;
    unsigned first = blockIdx.y * 32, start = blockIdx.x * 128;
    unsigned rows = min(32u, p.m - first);
    unsigned sub = wave >> 2;
    unsigned col_in_sub = (wave & 3) * 16 + lane;
    unsigned col = wave * 16 + lane;
    unsigned qg = h >> 4, qhalf = h & 1, qi = (h & 15) >> 1;
    __shared__ const uint8_t *base[2][32];
    __shared__ unsigned lengths[2][32];
    __shared__ Bytes query[2][2][8][32];
    __shared__ __align__(16) float qs[2][2][4][2][2][8];
    __shared__ __align__(16) float weights[2][2][2][2][8];

    uint32_t qr[2][2];
    uint32_t sc[2];
    float wt[2];
    load_query_raw(p, first, true, h, wave, qr[0], sc[0], wt[0]);
    load_query_raw(p, first + 1, rows > 1, h, wave, qr[1], sc[1], wt[1]);
    if (t < rows * 2) {
        unsigned r = t >> 1, sb = t & 1;
        unsigned row = first + r, len = p.lengths[row];
        if (len > p.n && !start && !sb) reject(err, HM_INVALID_ARGUMENT);
        len = min(len, p.n);
        unsigned pos = start + sb * 64;
        unsigned cnt = pos < len ? min(64u, len - pos) : 0u;
        const uint8_t *ptr = nullptr;
        if (cnt) {
            if (p.keys)
                ptr = p.keys + size_t(pos) * HM_KEY_BYTES;
            else {
                PageRow page;
                if (locate(p.pages, row, pos, page))
                    ptr = p.pages.data + page.key;
                else {
                    reject(err, HM_INVALID_ARGUMENT);
                    cnt = 0;
                }
            }
        }
        lengths[sb][r] = cnt;
        base[sb][r] = ptr;
    }
#pragma unroll
    for (unsigned rr = 0; rr < 2; ++rr) {
        if (rr < rows) {
            Bytes packed;
            packed[0] = index_bytes(qr[rr][0] & 0xffffu);
            packed[1] = index_bytes(qr[rr][0] >> 16);
            packed[2] = index_bytes(qr[rr][1] & 0xffffu);
            packed[3] = index_bytes(qr[rr][1] >> 16);
            query[0][rr][wave][h] = packed;
            if (wave < 4) qs[0][rr][wave][qg][qhalf][qi] = scale(sc[rr]) * 0.25f;
            if (!wave) weights[0][rr][qg][qhalf][qi] = wt[rr];
        }
    }
    sync_lds();
    if (!half) {
        for (unsigned r = 0; r < rows; ++r) {
            if (base[0][r] || base[1][r]) continue;
            unsigned pos = start + col;
            if (pos >= width) continue;
            p.logits[size_t(first + r) * width + pos] = -INFINITY;
            if constexpr (Emit) {
                if (!(col & 7)) {
                    unsigned len = min(p.lengths[first + r], p.n);
                    maxima[size_t(first + r) * ((width + 7) / 8) + pos / 8] =
                        emitted_key(0, pos / 8, len);
                }
            }
        }
    }
    const uint8_t *cached = nullptr;
    unsigned cached_len = 0;
    Bytes key_reg[8];
    float ks_reg[4];
#pragma unroll
    for (unsigned f = 0; f < 8; ++f) key_reg[f] = Bytes{};
#pragma unroll
    for (unsigned b = 0; b < 4; ++b) ks_reg[b] = 0.0f;
    unsigned pb = 0;
    for (unsigned r0 = 0; r0 < rows; r0 += 2) {
        unsigned nb = r0 + 2;
        bool has_next = nb < rows;
        load_query_raw(p, first + nb, has_next, h, wave, qr[0], sc[0], wt[0]);
        load_query_raw(p, first + nb + 1, nb + 1 < rows, h, wave, qr[1], sc[1], wt[1]);
#pragma unroll
        for (unsigned pr = 0; pr < 2; ++pr) {
            unsigned r = r0 + pr;
            if (r >= rows) continue;
            if (!(base[0][r] || base[1][r])) continue;
            const uint8_t *src = base[sub][r];
            unsigned cnt = lengths[sub][r];
            if (!src || src != cached || cnt > cached_len) {
                reload_keys(src, cnt, col_in_sub, key_reg, ks_reg);
                cached = src;
                cached_len = cnt;
            }
            float total[2];
#pragma unroll
            for (unsigned g = 0; g < 2; ++g) {
                float sum[8]{};
#pragma unroll
                for (unsigned b = 0; b < 4; ++b) {
                    Dot d{};
                    unsigned f0 = 2 * b;
                    d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                        true, query[pb][pr][f0][g * 16 + lane], true, key_reg[f0], d, false);
                    d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                        true, query[pb][pr][f0 + 1][g * 16 + lane], true, key_reg[f0 + 1], d,
                        false);
                    float ksb = ks_reg[b];
                    float4 qlo = load<float4>(&qs[pb][pr][b][g][half][0]);
                    sum[0] += float(d[0]) * qlo.x * ksb;
                    sum[1] += float(d[1]) * qlo.y * ksb;
                    sum[2] += float(d[2]) * qlo.z * ksb;
                    sum[3] += float(d[3]) * qlo.w * ksb;
                    float4 qhi = load<float4>(&qs[pb][pr][b][g][half][4]);
                    sum[4] += float(d[4]) * qhi.x * ksb;
                    sum[5] += float(d[5]) * qhi.y * ksb;
                    sum[6] += float(d[6]) * qhi.z * ksb;
                    sum[7] += float(d[7]) * qhi.w * ksb;
                }
                float tg = 0;
                bool invalid = false;
                float4 wlo = load<float4>(&weights[pb][pr][g][half][0]);
                invalid |= !isfinite(sum[0]);
                tg += fmaxf(sum[0], 0.f) * wlo.x;
                invalid |= !isfinite(sum[1]);
                tg += fmaxf(sum[1], 0.f) * wlo.y;
                invalid |= !isfinite(sum[2]);
                tg += fmaxf(sum[2], 0.f) * wlo.z;
                invalid |= !isfinite(sum[3]);
                tg += fmaxf(sum[3], 0.f) * wlo.w;
                float4 whi = load<float4>(&weights[pb][pr][g][half][4]);
                invalid |= !isfinite(sum[4]);
                tg += fmaxf(sum[4], 0.f) * whi.x;
                invalid |= !isfinite(sum[5]);
                tg += fmaxf(sum[5], 0.f) * whi.y;
                invalid |= !isfinite(sum[6]);
                tg += fmaxf(sum[6], 0.f) * whi.z;
                invalid |= !isfinite(sum[7]);
                tg += fmaxf(sum[7], 0.f) * whi.w;
                if (invalid && col_in_sub < cnt) reject(err);
                tg += exchange<16>(tg);
                total[g] = tg;
            }
            float out = total[1] + total[0];
            if (!half) {
                unsigned pos = start + col;
                float o = -INFINITY;
                if (pos < width && col_in_sub < cnt) {
                    o = out;
                    if (!isfinite(o)) reject(err);
                }
                if (pos < width) p.logits[size_t(first + r) * width + pos] = o;
                if constexpr (Emit) {
                    unsigned high = score_key(o);
                    high = max(high, exchange<4>(high));
                    high = max(high, exchange<2>(high));
                    high = max(high, exchange<1>(high));
                    if (!(lane & 7) && pos < width) {
                        unsigned len = min(p.lengths[first + r], p.n);
                        maxima[size_t(first + r) * ((width + 7) / 8) + pos / 8] =
                            emitted_key(high, pos / 8, len);
                    }
                }
            }
        }
        if (!has_next) break;
#pragma unroll
        for (unsigned rr = 0; rr < 2; ++rr) {
            if (nb + rr < rows) {
                Bytes packed;
                packed[0] = index_bytes(qr[rr][0] & 0xffffu);
                packed[1] = index_bytes(qr[rr][0] >> 16);
                packed[2] = index_bytes(qr[rr][1] & 0xffffu);
                packed[3] = index_bytes(qr[rr][1] >> 16);
                query[pb ^ 1][rr][wave][h] = packed;
                if (wave < 4) qs[pb ^ 1][rr][wave][qg][qhalf][qi] = scale(sc[rr]) * 0.25f;
                if (!wave) weights[pb ^ 1][rr][qg][qhalf][qi] = wt[rr];
            }
        }
        sync_lds();
        pb ^= 1;
    }
}
} // namespace arm_c
#endif // IDX16_BENCH_NO_DEVICE

// ---------------------------------------------------------------------------
// Device/host infrastructure
// ---------------------------------------------------------------------------
constexpr size_t kMemLimit = size_t(240) * 1024 * 1024; // strict < 240 MiB
constexpr unsigned kDefaultReps = 10;
constexpr unsigned kDefaultWarmup = 2;
constexpr unsigned kDefaultFlushMb = 64;
constexpr unsigned kMaxFlushMb = 256;
// Distinct arm fills: a store missing on both arms leaves different words.
constexpr uint8_t kPoisonA = 0xA5;
constexpr uint8_t kPoisonB = 0x5A;

struct MemTracker {
    size_t cur = 0;
    size_t peak = 0;
    bool overflow = false;
    bool add(size_t bytes) {
        if (bytes >= kMemLimit || cur >= kMemLimit - bytes) {
            overflow = true;
            std::fprintf(stderr, "SIZE_BUDGET FAIL: current=%zu add=%zu limit=%zu\n", cur, bytes,
                         kMemLimit);
            return false;
        }
        cur += bytes;
        if (cur > peak) peak = cur;
        return true;
    }
    void sub(size_t bytes) {
        if (bytes > cur) {
            std::fprintf(stderr, "internal memory accounting error\n");
            cur = 0;
        } else {
            cur -= bytes;
        }
    }
};

// Sticky teardown failures: destructors keep running, main checks this before
// printing PASS / returning 0.
inline int &hip_cleanup_errors() {
    static int count = 0;
    return count;
}
inline void reset_hip_cleanup_errors() { hip_cleanup_errors() = 0; }

inline bool check_hip(hipError_t e, const char *what) {
    if (e == hipSuccess) return true;
    std::fprintf(stderr, "HIP error during %s: %s\n", what, hipGetErrorString(e));
    return false;
}
inline void check_hip_cleanup(hipError_t e, const char *what) {
    if (!check_hip(e, what)) ++hip_cleanup_errors();
}
inline bool final_pass(bool budget_ok, bool speed_ok) {
    return budget_ok && speed_ok && hip_cleanup_errors() == 0;
}

template <class T>
struct DevBuf {
    T *p = nullptr;
    size_t bytes = 0;
    MemTracker *tracker = nullptr;
    DevBuf() = default;
    DevBuf(const DevBuf &) = delete;
    DevBuf &operator=(const DevBuf &) = delete;
    ~DevBuf() { release(); }
    bool alloc(MemTracker &tr, size_t count) {
        release();
        if (count > SIZE_MAX / sizeof(T)) {
            std::fprintf(stderr, "DevBuf size overflow: %zu * %zu\n", count, sizeof(T));
            return false;
        }
        const size_t nbytes = count * sizeof(T);
        if (!tr.add(nbytes)) return false;
        void *raw = nullptr;
        const hipError_t e = hipMalloc(&raw, nbytes ? nbytes : 1);
        if (e != hipSuccess) {
            tr.sub(nbytes);
            std::fprintf(stderr, "hipMalloc(%zu) failed: %s\n", nbytes, hipGetErrorString(e));
            return false;
        }
        p = static_cast<T *>(raw);
        bytes = nbytes;
        tracker = &tr;
        return true;
    }
    void release() {
        if (p) {
            check_hip_cleanup(hipFree(p), "hipFree");
            p = nullptr;
        }
        if (tracker) {
            tracker->sub(bytes);
            bytes = 0;
            tracker = nullptr;
        }
    }
    bool copy_from(const T *src, size_t count) const {
        if (!p || !count) return true;
        return check_hip(hipMemcpy(p, src, count * sizeof(T), hipMemcpyHostToDevice), "H2D copy");
    }
};

template <class T>
struct HostBuf {
    std::unique_ptr<T[]> data;
    size_t count = 0;
    size_t bytes = 0;
    MemTracker *tracker = nullptr;
    HostBuf() = default;
    HostBuf(const HostBuf &) = delete;
    HostBuf &operator=(const HostBuf &) = delete;
    ~HostBuf() { release(); }
    T *ptr() { return data.get(); }
    const T *ptr() const { return data.get(); }
    size_t size() const { return count; }
    T &operator[](size_t i) { return data[i]; }
    const T &operator[](size_t i) const { return data[i]; }
    bool alloc(MemTracker &tr, size_t n) {
        release();
        if (n > SIZE_MAX / sizeof(T)) {
            std::fprintf(stderr, "HostBuf size overflow: %zu * %zu\n", n, sizeof(T));
            return false;
        }
        const size_t nbytes = n * sizeof(T);
        // Charge the budget strictly before obtaining storage; roll back on throw.
        if (!tr.add(nbytes)) return false;
        T *raw = nullptr;
        try {
            raw = n ? new T[n]{} : nullptr;
        } catch (...) {
            tr.sub(nbytes);
            std::fprintf(stderr, "HostBuf alloc(%zu) failed\n", nbytes);
            return false;
        }
        data.reset(raw);
        count = n;
        bytes = nbytes;
        tracker = &tr;
        return true;
    }
    void release() {
        data.reset();
        count = 0;
        if (tracker) {
            tracker->sub(bytes);
            tracker = nullptr;
        }
        bytes = 0;
    }
};

struct EventGuard {
    hipEvent_t ev = nullptr;
    ~EventGuard() { release(); }
    bool create() { return check_hip(hipEventCreate(&ev), "hipEventCreate"); }
    void release() {
        if (ev) {
            check_hip_cleanup(hipEventDestroy(ev), "hipEventDestroy");
            ev = nullptr;
        }
    }
};

struct StreamGuard {
    hipStream_t stream = nullptr;
    ~StreamGuard() { release(); }
    bool create() { return check_hip(hipStreamCreate(&stream), "hipStreamCreate"); }
    void release() {
        if (stream) {
            check_hip_cleanup(hipStreamDestroy(stream), "hipStreamDestroy");
            stream = nullptr;
        }
    }
};

#ifndef IDX16_BENCH_NO_DEVICE
__global__ __launch_bounds__(256) void bench_flush_kernel(const uint4 *buf, size_t words,
                                                          uint32_t *sink) {
    const uint32_t tid = threadIdx.x;
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    uint32_t acc = 0;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + tid; i < words; i += stride) {
        const uint4 v = buf[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    __shared__ uint32_t s[256];
    s[tid] = acc;
    __syncthreads();
    for (uint32_t off = 128; off; off >>= 1) {
        if (tid < off) s[tid] ^= s[tid + off];
        __syncthreads();
    }
    if (!tid) atomicXor(sink, s[0]);
}
#endif // IDX16_BENCH_NO_DEVICE

inline uint32_t poison_word(uint8_t b) { return 0x01010101u * uint32_t(b); }
inline void poison_fill(uint32_t *dst, size_t words, uint8_t b) {
    std::fill(dst, dst + words, poison_word(b));
}
inline bool parity_words_match(const uint32_t *a, const uint32_t *b, size_t words) {
    return std::memcmp(a, b, words * sizeof(uint32_t)) == 0;
}

struct Grid {
    unsigned x, y;
};
inline Grid tile_grid(unsigned m, unsigned n) { // legacy / v2: 64 keys, 16 rows
    return {(n + 63u) / 64u, (m + 15u) / 16u};
}
inline Grid tile_grid_v3(unsigned m, unsigned n) { // v3: 128 keys, 32 rows
    return {(n + 127u) / 128u, (m + 31u) / 32u};
}
struct RowBlock {
    unsigned first, rows;
};
inline RowBlock row_block(unsigned by, unsigned m) { // legacy / v2
    const unsigned first = by * 16u;
    return {first, m > first ? std::min(16u, m - first) : 0u};
}
inline RowBlock row_block_v3(unsigned by, unsigned m) {
    const unsigned first = by * 32u;
    return {first, m > first ? std::min(32u, m - first) : 0u};
}

bool launch_flush(const uint4 *buf, size_t words, uint32_t *sink, hipStream_t stream) {
    if (!words) return true;
#ifdef __HIPCC__
    bench_flush_kernel<<<1024, 256, 0, stream>>>(buf, words, sink);
#else
    (void)buf;
    (void)words;
    (void)sink;
    (void)stream;
#endif
    return check_hip(hipGetLastError(), "flush launch");
}

bool launch_arm_a(const hm_index &p, unsigned *maxima, unsigned *err, hipStream_t stream) {
    const Grid g = tile_grid(p.m, p.n);
#ifdef __HIPCC__
    const dim3 grid(g.x, g.y);
    arm_a::index_tile<16, false, true, 1><<<grid, 256, 0, stream>>>(p, maxima, err);
#else
    (void)g;
    (void)p;
    (void)maxima;
    (void)err;
    (void)stream;
#endif
    return check_hip(hipGetLastError(), "arm_a launch");
}
bool launch_arm_b(const hm_index &p, unsigned *maxima, unsigned *err, hipStream_t stream) {
    const Grid g = tile_grid(p.m, p.n);
#ifdef __HIPCC__
    const dim3 grid(g.x, g.y);
    arm_b::index_tile_v2<16, false, true, 1><<<grid, 256, 0, stream>>>(p, maxima, err);
#else
    (void)g;
    (void)p;
    (void)maxima;
    (void)err;
    (void)stream;
#endif
    return check_hip(hipGetLastError(), "arm_b launch");
}
bool launch_arm_c(const hm_index &p, unsigned *maxima, unsigned *err, hipStream_t stream) {
    const Grid g = tile_grid_v3(p.m, p.n);
#ifdef __HIPCC__
    const dim3 grid(g.x, g.y);
    arm_c::index_tile_v3<true><<<grid, 256, 0, stream>>>(p, maxima, err);
#else
    (void)g;
    (void)p;
    (void)maxima;
    (void)err;
    (void)stream;
#endif
    return check_hip(hipGetLastError(), "arm_c launch");
}

u64 mix64(u64 x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}
void fill_row(uint8_t *dst, u64 seed, const uint8_t scales[4]) {
    for (unsigned j = 0; j < 8; ++j) {
        const u64 v = mix64(seed + j);
        std::memcpy(dst + 8 * j, &v, sizeof(v));
    }
    for (unsigned b = 0; b < 4; ++b) dst[64 + b] = scales[b];
}
const uint8_t kScalesModerate[4] = {127, 126, 125, 124};
const uint8_t kScalesLow[4] = {0, 1, 2, 127};

struct Fixture {
    unsigned m = 0, n = 0;
    bool use_pages = false;
    uint32_t source = HM_SOURCE_20, stride = 0, page_count = 0;
    HostBuf<uint8_t> q, keys, pages;
    HostBuf<float> weights;
    HostBuf<uint32_t> lengths, table;
    bool ok = true;

    Fixture(MemTracker &mem, unsigned m_, unsigned n_, bool pages_ = false,
            uint32_t source_ = HM_SOURCE_20)
        : m(m_), n(n_), use_pages(pages_), source(source_) {
        ok = ok && q.alloc(mem, size_t(m) * 32 * HM_KEY_BYTES);
        ok = ok && weights.alloc(mem, size_t(m) * 32);
        ok = ok && lengths.alloc(mem, m);
        if (ok)
            for (unsigned r = 0; r < m; ++r) lengths[r] = n;
        if (!use_pages) {
            ok = ok && keys.alloc(mem, size_t(n) * HM_KEY_BYTES);
        } else {
            const uint32_t rt = source == HM_SOURCE_20 ? 1u : 2u;
            const uint32_t tpp = HM_PAGE_TOKENS / rt;
            stride = (n + tpp - 1) / tpp;
            page_count = 8;
            if (stride > page_count) page_count = stride;
            ok = ok && pages.alloc(mem, size_t(page_count) * HM_KV_PAGE_BYTES);
            ok = ok && table.alloc(mem, size_t(m) * stride);
        }
    }

    void fill_common(u64 seed, const uint8_t sc[4]) {
        if (!ok) return;
        for (unsigned r = 0; r < m; ++r) {
            for (unsigned h = 0; h < 32; ++h) {
                uint8_t s[4];
                for (unsigned b = 0; b < 4; ++b) s[b] = sc[(b + h) % 4];
                fill_row(q.ptr() + (size_t(r) * 32 + h) * HM_KEY_BYTES,
                         seed ^ (u64(r) * 0x1000003u + h * 0x10001u), s);
                const u64 wv = mix64(seed ^ (0x5000ull + u64(r) * 32 + h));
                weights[size_t(r) * 32 + h] =
                    static_cast<float>(int((wv >> 32) % 2001u) - 1000) * 1e-3f;
            }
        }
    }
    void fill_flat(u64 seed, const uint8_t sc[4]) {
        if (!ok) return;
        fill_common(seed, sc);
        for (unsigned k = 0; k < n; ++k) {
            uint8_t s[4];
            for (unsigned b = 0; b < 4; ++b) s[b] = sc[(b + k) % 4];
            fill_row(keys.ptr() + size_t(k) * HM_KEY_BYTES,
                     seed ^ (u64(k) * 0x9e3779b97f4a7c15ull), s);
        }
    }
    void release_all() {
        q.release();
        keys.release();
        pages.release();
        weights.release();
        lengths.release();
        table.release();
    }
    void fill_paged(u64 seed, const uint8_t sc[4]) {
        if (!ok) return;
        fill_common(seed, sc);
        for (uint32_t pg = 0; pg < page_count; ++pg) {
            uint8_t *base = pages.ptr() + size_t(pg) * HM_KV_PAGE_BYTES + HM_PAGE_KEY_OFFSET;
            for (uint32_t i = 0; i < HM_PAGE_ROWS; ++i) {
                uint8_t s[4];
                for (unsigned b = 0; b < 4; ++b) s[b] = sc[(b + i + pg) % 4];
                fill_row(base + size_t(i) * HM_KEY_BYTES,
                         seed ^ (u64(pg) * 0x9e3779b97f4a7c15ull ^ u64(i) * 0x1000003ull), s);
            }
        }
        for (unsigned r = 0; r < m; ++r)
            for (uint32_t l = 0; l < stride; ++l)
                table[size_t(r) * stride + l] = (r * 7 + l * 3 + 1) % page_count;
    }
};

struct DeviceInputs {
    DevBuf<uint8_t> q, keys, pages;
    DevBuf<uint32_t> table;
    DevBuf<float> weights;
    DevBuf<uint32_t> lengths;
    HostBuf<uint32_t> host_lengths;
    hm_index p{};
    unsigned m = 0, n = 0;

    bool upload(Fixture &f, MemTracker &mem, hipStream_t stream) {
        (void)stream;
        if (!f.ok) return false;
        m = f.m;
        n = f.n;
        if (!q.alloc(mem, f.q.size()) || !weights.alloc(mem, f.weights.size()) ||
            !lengths.alloc(mem, f.lengths.size()) || !host_lengths.alloc(mem, f.lengths.size()))
            return false;
        if (!q.copy_from(f.q.ptr(), f.q.size()) ||
            !weights.copy_from(f.weights.ptr(), f.weights.size()) ||
            !lengths.copy_from(f.lengths.ptr(), f.lengths.size()))
            return false;
        std::memcpy(host_lengths.ptr(), f.lengths.ptr(), f.lengths.size() * sizeof(uint32_t));
        if (!f.use_pages) {
            if (!keys.alloc(mem, f.keys.size()) || !keys.copy_from(f.keys.ptr(), f.keys.size()))
                return false;
        } else {
            if (!pages.alloc(mem, f.pages.size()) ||
                !pages.copy_from(f.pages.ptr(), f.pages.size()) ||
                !table.alloc(mem, f.table.size()) ||
                !table.copy_from(f.table.ptr(), f.table.size()))
                return false;
        }
        p = hm_index{};
        p.q = q.p;
        p.keys = f.use_pages ? nullptr : keys.p;
        p.weights = weights.p;
        p.lengths = lengths.p;
        p.m = f.m;
        p.n = f.n;
        if (f.use_pages) {
            p.pages.data = pages.p;
            p.pages.table = table.p;
            p.pages.table_stride = f.stride;
            p.pages.page_count = f.page_count;
            p.pages.source = f.source;
        }
        return true;
    }
};

bool validate_slice(const char *name, unsigned row0, unsigned rows, unsigned n, unsigned blocks,
                    uint32_t err, uint32_t expect_err, bool expect_finite,
                    const uint32_t *lens, const uint32_t *h_logits, const uint32_t *h_maxima) {
    if (err != expect_err) {
        std::fprintf(stderr, "PARITY FAIL %s rows=%u: err=%u want=%u\n", name, row0, err,
                     expect_err);
        return false;
    }
    const bool finite_ok = expect_finite && expect_err == 0;
    for (unsigned r = 0; r < rows; ++r) {
        const uint32_t raw_len = lens[r];
        const uint32_t len = std::min<uint32_t>(raw_len, n);
        const size_t lb = size_t(r) * n;
        for (uint32_t pos = len; pos < n; ++pos) {
            if (h_logits[lb + pos] != 0xff800000u) {
                std::fprintf(stderr, "PARITY FAIL %s row=%u pos=%u: expected -INF\n", name, row0 + r,
                             pos);
                return false;
            }
        }
        if (finite_ok) {
            for (uint32_t pos = 0; pos < len; ++pos) {
                if (!std::isfinite(bitcast_f32(h_logits[lb + pos]))) {
                    std::fprintf(stderr, "PARITY FAIL %s row=%u pos=%u: nonfinite logit\n", name,
                                 row0 + r, pos);
                    return false;
                }
            }
        }
        const size_t mb = size_t(r) * blocks;
        for (unsigned b = 0; b < blocks; ++b) {
            u32 high = 0;
            for (unsigned j = 0; j < 8; ++j) {
                const unsigned pos = b * 8 + j;
                if (pos < n) {
                    const u32 k = score_key(bitcast_f32(h_logits[lb + pos]));
                    if (k > high) high = k;
                }
            }
            const u32 want = emitted_key(high, b, len);
            if (h_maxima[mb + b] != want) {
                std::fprintf(stderr,
                             "PARITY FAIL %s row=%u block=%u: maxima=0x%08x want=0x%08x\n", name,
                             row0 + r, b, h_maxima[mb + b], want);
                return false;
            }
        }
    }
    return true;
}

template <class SliceCheck>
bool parity_shape(const hm_index &base, unsigned m, unsigned n, DevBuf<uint32_t> &d_maxima,
                  DevBuf<uint32_t> &d_err_a, DevBuf<uint32_t> &d_err_b,
                  DevBuf<uint32_t> &d_err_c, hipStream_t stream, MemTracker &mem,
                  SliceCheck check_slice) {
    const unsigned blocks = (n + 7) / 8;
    const unsigned rows_per = 32;
    const unsigned max_rows = std::min(rows_per, m);
    HostBuf<uint32_t> h_logits, h_maxima, h_chunk;
    if (!h_logits.alloc(mem, size_t(max_rows) * n) ||
        !h_maxima.alloc(mem, size_t(max_rows) * blocks) ||
        !h_chunk.alloc(mem, size_t(1) << 18))
        return false;
    for (unsigned row0 = 0; row0 < m; row0 += rows_per) {
        const unsigned rows = std::min(rows_per, m - row0);
        const size_t logit_words = size_t(rows) * n;
        const size_t maxima_words = size_t(rows) * blocks;
        hm_index p = base;
        p.m = rows;
        p.q = base.q + size_t(row0) * 32 * HM_KEY_BYTES;
        p.weights = base.weights + size_t(row0) * 32;
        p.lengths = base.lengths + row0;
        p.logits = base.logits + size_t(row0) * n;
        if (base.pages.table)
            p.pages.table = base.pages.table + size_t(row0) * base.pages.table_stride;
        unsigned *max_slice = d_maxima.p + size_t(row0) * blocks;
        uint8_t *logit_bytes = reinterpret_cast<uint8_t *>(p.logits);
        uint8_t *max_bytes = reinterpret_cast<uint8_t *>(max_slice);

        if (!check_hip(hipMemsetAsync(logit_bytes, kPoisonA, logit_words * 4, stream),
                       "poison A logits") ||
            !check_hip(hipMemsetAsync(max_bytes, kPoisonA, maxima_words * 4, stream),
                       "poison A maxima") ||
            !check_hip(hipMemsetAsync(d_err_a.p, 0, sizeof(uint32_t), stream), "zero err A"))
            return false;
        if (!launch_arm_a(p, max_slice, d_err_a.p, stream)) return false;
        if (!check_hip(hipStreamSynchronize(stream), "sync A")) return false;
        if (!check_hip(hipMemcpy(h_logits.ptr(), p.logits, logit_words * 4, hipMemcpyDeviceToHost),
                       "read A logits") ||
            !check_hip(hipMemcpy(h_maxima.ptr(), max_slice, maxima_words * 4,
                                 hipMemcpyDeviceToHost),
                       "read A maxima"))
            return false;
        uint32_t err_a = 0;
        if (!check_hip(hipMemcpy(&err_a, d_err_a.p, sizeof(uint32_t), hipMemcpyDeviceToHost),
                       "read err A"))
            return false;

        // Distinct B fill: a store missing on both legacy and a candidate leaves
        // 0xA5A5A5A5 vs 0x5A5A5A5A and fails the raw-word compare below.
        for (int arm = 1; arm <= 2; ++arm) {
            unsigned *err_p = arm == 1 ? d_err_b.p : d_err_c.p;
            const char *tag = arm == 1 ? "v2" : "v3";
            if (!check_hip(hipMemsetAsync(logit_bytes, kPoisonB, logit_words * 4, stream),
                           "poison candidate logits") ||
                !check_hip(hipMemsetAsync(max_bytes, kPoisonB, maxima_words * 4, stream),
                           "poison candidate maxima") ||
                !check_hip(hipMemsetAsync(err_p, 0, sizeof(uint32_t), stream),
                           "zero candidate err"))
                return false;
            const bool launched =
                arm == 1 ? launch_arm_b(p, max_slice, err_p, stream)
                         : launch_arm_c(p, max_slice, err_p, stream);
            if (!launched) return false;
            if (!check_hip(hipStreamSynchronize(stream), "sync candidate")) return false;
            uint32_t err_b = 0;
            if (!check_hip(hipMemcpy(&err_b, err_p, sizeof(uint32_t), hipMemcpyDeviceToHost),
                           "read candidate err"))
                return false;
            if (err_a != err_b) {
                std::fprintf(stderr, "PARITY FAIL rows=%u: err legacy=%u %s=%u\n", row0, err_a,
                             tag, err_b);
                return false;
            }
            const size_t chunk = h_chunk.size();
            for (size_t off = 0; off < logit_words; off += chunk) {
                const size_t cnt = std::min(chunk, logit_words - off);
                if (!check_hip(hipMemcpy(h_chunk.ptr(), p.logits + off, cnt * 4,
                                         hipMemcpyDeviceToHost),
                               "read candidate logits"))
                    return false;
                if (!parity_words_match(h_chunk.ptr(), h_logits.ptr() + off, cnt)) {
                    std::fprintf(stderr, "PARITY FAIL rows=%u: %s logit mismatch at word %zu\n",
                                 row0, tag, off);
                    return false;
                }
            }
            for (size_t off = 0; off < maxima_words; off += chunk) {
                const size_t cnt = std::min(chunk, maxima_words - off);
                if (!check_hip(hipMemcpy(h_chunk.ptr(), max_slice + off, cnt * 4,
                                         hipMemcpyDeviceToHost),
                               "read candidate maxima"))
                    return false;
                if (!parity_words_match(h_chunk.ptr(), h_maxima.ptr() + off, cnt)) {
                    std::fprintf(stderr, "PARITY FAIL rows=%u: %s maxima mismatch at word %zu\n",
                                 row0, tag, off);
                    return false;
                }
            }
        }
        if (!check_slice(row0, rows, err_a, h_logits.ptr(), h_maxima.ptr())) return false;
    }
    return true;
}

bool run_edge_case(const char *name, Fixture &f, uint32_t expect_err, bool expect_finite,
                   MemTracker &mem, hipStream_t stream) {
    if (!f.ok) return false;
    DeviceInputs in;
    if (!in.upload(f, mem, stream)) return false;
    const unsigned blocks = (f.n + 7) / 8;
    DevBuf<float> d_logits;
    DevBuf<uint32_t> d_maxima, d_err_a, d_err_b, d_err_c;
    if (!d_logits.alloc(mem, size_t(f.m) * f.n) ||
        !d_maxima.alloc(mem, size_t(f.m) * blocks) || !d_err_a.alloc(mem, 1) ||
        !d_err_b.alloc(mem, 1) || !d_err_c.alloc(mem, 1))
        return false;
    hm_index base = in.p;
    base.logits = d_logits.p;
    const bool ok = parity_shape(base, in.m, in.n, d_maxima, d_err_a, d_err_b, d_err_c, stream,
                                 mem,
                                 [&](unsigned row0, unsigned rows, uint32_t err,
                                     const uint32_t *hl, const uint32_t *hm) {
                                     return validate_slice(name, row0, rows, in.n, blocks, err,
                                                           expect_err, expect_finite,
                                                           in.host_lengths.ptr() + row0, hl, hm);
                                 });
    if (ok) std::printf("PARITY %-34s n=%u m=%u err=%u ok\n", name, f.n, f.m, expect_err);
    return ok;
}

bool run_edge_suite(MemTracker &mem, hipStream_t stream) {
    // Scale codes 0/1/2 (subnormal/tiny) and 127 (1.0).
    {
        Fixture f(mem, 16, 67, false);
        if (!f.ok) return false;
        f.fill_flat(0x101u, kScalesLow);
        if (!run_edge_case("scale_low_012", f, HM_OK, true, mem, stream)) return false;
    }
    {
        Fixture f(mem, 16, 131, false);
        if (!f.ok) return false;
        f.fill_flat(0x102u, kScalesModerate);
        if (!run_edge_case("partial_tail_131", f, HM_OK, true, mem, stream)) return false;
    }
    {
        // Adversarial d=2, qs=scale(254), ks=scale(10): legacy 512.0f finite.
        Fixture f(mem, 16, 64, false);
        if (!f.ok) return false;
        for (unsigned r = 0; r < 16; ++r)
            for (unsigned h = 0; h < 32; ++h) {
                uint8_t *row = f.q.ptr() + (size_t(r) * 32 + h) * HM_KEY_BYTES;
                std::memset(row, 0, HM_KEY_BYTES);
                for (unsigned b = 0; b < 4; ++b) row[64 + b] = 127;
                f.weights[size_t(r) * 32 + h] = 0.0f;
            }
        for (unsigned k = 0; k < 64; ++k) {
            uint8_t *row = f.keys.ptr() + size_t(k) * HM_KEY_BYTES;
            std::memset(row, 0, HM_KEY_BYTES);
            for (unsigned b = 0; b < 4; ++b) row[64 + b] = 127;
        }
        f.q[0] = 0x01; // first nibble -> doubled E2M1 value +1
        f.keys[0] = 0x02; // -> doubled E2M1 value +2, dot = 2
        f.q[64] = 254;
        f.keys[64] = 10;
        f.weights[0] = 1.0f;
        if (!run_edge_case("adversarial_d2_qs254_ks10", f, HM_OK, true, mem, stream)) return false;
    }
    {
        // qs=ks=scale(254) with nonzero dot overflows sum to +Inf.
        Fixture f(mem, 16, 64, false);
        if (!f.ok) return false;
        for (unsigned r = 0; r < 16; ++r)
            for (unsigned h = 0; h < 32; ++h) {
                uint8_t *row = f.q.ptr() + (size_t(r) * 32 + h) * HM_KEY_BYTES;
                std::memset(row, 0, HM_KEY_BYTES);
                for (unsigned b = 0; b < 4; ++b) row[64 + b] = 254;
                f.weights[size_t(r) * 32 + h] = 1.0f;
            }
        for (unsigned k = 0; k < 64; ++k) {
            uint8_t *row = f.keys.ptr() + size_t(k) * HM_KEY_BYTES;
            std::memset(row, 0, HM_KEY_BYTES);
            for (unsigned b = 0; b < 4; ++b) row[64 + b] = 254;
        }
        f.q[0] = 0x01;
        f.keys[0] = 0x02;
        if (!run_edge_case("scale_254_sum_pos_inf", f, HM_NONFINITE, false, mem, stream))
            return false;
    }
    {
        Fixture f(mem, 16, 67, false);
        if (!f.ok) return false;
        f.fill_flat(0x104u, kScalesModerate);
        f.q[(3 * 32 + 5) * HM_KEY_BYTES + 64] = 255; // reachable q NaN scale
        if (!run_edge_case("q_scale_255_nan", f, HM_NONFINITE, false, mem, stream)) return false;
    }
    {
        Fixture f(mem, 16, 67, false);
        if (!f.ok) return false;
        f.fill_flat(0x105u, kScalesModerate);
        f.keys[size_t(7) * HM_KEY_BYTES + 64] = 255; // reachable key NaN scale
        if (!run_edge_case("k_scale_255_nan", f, HM_NONFINITE, false, mem, stream)) return false;
    }
    {
        Fixture f(mem, 16, 131, false);
        if (!f.ok) return false;
        f.fill_flat(0x106u, kScalesModerate);
        for (unsigned r = 0; r < 16; ++r) f.lengths[r] = 10;
        f.keys[size_t(20) * HM_KEY_BYTES + 64] = 255; // unreachable beyond len
        if (!run_edge_case("k_scale_255_beyond_len", f, HM_OK, true, mem, stream)) return false;
    }
    {
        Fixture f(mem, 16, 67, false);
        if (!f.ok) return false;
        f.fill_flat(0x107u, kScalesModerate);
        f.weights[0] = INFINITY;
        if (!run_edge_case("weight_pos_inf", f, HM_NONFINITE, false, mem, stream)) return false;
    }
    {
        Fixture f(mem, 16, 67, false);
        if (!f.ok) return false;
        f.fill_flat(0x108u, kScalesModerate);
        f.weights[0] = -INFINITY;
        f.weights[3] = NAN;
        f.weights[16] = bitcast_f32(0x7fc00042u);
        f.weights[17] = bitcast_f32(0x7fc00044u);
        if (!run_edge_case("weight_neg_inf_nan", f, HM_NONFINITE, false, mem, stream)) return false;
    }
    {
        Fixture f(mem, 16, 409647, false);
        if (!f.ok) return false;
        f.fill_flat(0x109u, kScalesModerate);
        if (!run_edge_case("partial_tail_409647", f, HM_OK, true, mem, stream)) return false;
    }
    {
        Fixture f(mem, 16, 1025, false);
        if (!f.ok) return false;
        f.fill_flat(0x10au, kScalesModerate);
        const uint32_t lens[16] = {1025, 0,   1,    63,   64,   65,   128,  192,
                                   193,  512, 513,  1023, 1024, 1025, 257,  77};
        for (unsigned r = 0; r < 16; ++r) f.lengths[r] = lens[r];
        if (!run_edge_case("ragged_null_base", f, HM_OK, true, mem, stream)) return false;
    }
    {
        Fixture f(mem, 16, 1025, false);
        if (!f.ok) return false;
        f.fill_flat(0x10bu, kScalesModerate);
        for (unsigned r = 0; r < 16; ++r) f.lengths[r] = 0;
        if (!run_edge_case("all_null_rows", f, HM_OK, true, mem, stream)) return false;
    }
    {
        Fixture f(mem, 16, 257, false);
        if (!f.ok) return false;
        f.fill_flat(0x10cu, kScalesModerate);
        f.lengths[0] = 258; // len > n rejected by block 0
        if (!run_edge_case("invalid_len_gt_n", f, HM_INVALID_ARGUMENT, false, mem, stream))
            return false;
    }
    {
        Fixture f(mem, 16, 129, true, HM_SOURCE_20);
        if (!f.ok) return false;
        f.fill_paged(0x10du, kScalesModerate);
        f.table[0 * f.stride + 1] = UINT32_MAX; // row 0 pos=128 locate fails
        if (!run_edge_case("pages_locate_fail_pinned", f, HM_INVALID_ARGUMENT, false, mem, stream))
            return false;
    }
    const uint32_t sources[4] = {HM_SOURCE_2, HM_SOURCE_8, HM_SOURCE_14, HM_SOURCE_20};
    for (uint32_t src : sources) {
        Fixture f(mem, 16, 131, true, src);
        if (!f.ok) return false;
        f.fill_paged(0x10eu + src, kScalesModerate);
        char name[64];
        std::snprintf(name, sizeof(name), "pages_src_%u", src);
        if (!run_edge_case(name, f, HM_OK, true, mem, stream)) return false;
    }
    {
        Fixture f(mem, 16, 131, false);
        if (!f.ok) return false;
        f.fill_flat(0x10fu, kScalesModerate);
        for (unsigned k = 1; k < f.n; ++k)
            std::memcpy(f.keys.ptr() + size_t(k) * HM_KEY_BYTES, f.keys.ptr(),
                        HM_KEY_BYTES);
        if (!run_edge_case("ties_identical_keys", f, HM_OK, true, mem, stream)) return false;
    }
    {
        Fixture f(mem, 11, 129, false);
        if (!f.ok) return false;
        f.fill_flat(0x110u, kScalesModerate);
        if (!run_edge_case("rows_m11_partial_tile", f, HM_OK, true, mem, stream)) return false;
    }
    {
        Fixture f(mem, 17, 131, false);
        if (!f.ok) return false;
        f.fill_flat(0x111u, kScalesModerate);
        if (!run_edge_case("rows_m17_two_row_blocks", f, HM_OK, true, mem, stream)) return false;
    }
    return true;
}

struct Options {
    std::vector<unsigned> ms{16, 32, 64};
    std::vector<unsigned> ns{65536, 131072, 262144, 409600, 409647};
    unsigned reps = kDefaultReps;
    unsigned warmup = kDefaultWarmup;
    unsigned flush_mb = kDefaultFlushMb;
};

void usage(const char *prog) {
    std::printf(
        "Usage: %s [--m 16,32,64] [--n 65536,131072,262144,409600,409647]\n"
        "          [--reps 10] [--warmup 2] [--flush-mb 64]\n"
        "Strict device+host MemTracker budget is < 240 MiB.\n",
        prog);
}

bool parse_u32_span(const char *s, size_t len, unsigned &out, unsigned max_value) {
    if (!s || len == 0) return false;
    uint64_t v = 0;
    for (size_t i = 0; i < len; ++i) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c < '0' || c > '9') return false;
        v = v * 10 + uint64_t(c - '0');
        if (v > max_value) return false;
    }
    out = static_cast<unsigned>(v);
    return true;
}

bool parse_u32(const char *text, unsigned &out, unsigned max_value) {
    return text && parse_u32_span(text, std::strlen(text), out, max_value);
}

bool parse_list(const char *text, std::vector<unsigned> &out, unsigned max_value) {
    out.clear();
    if (!text || !*text) return false;
    const char *p = text;
    const char *const end = text + std::strlen(text);
    while (p < end) {
        const char *comma = static_cast<const char *>(std::memchr(p, ',', size_t(end - p)));
        const size_t len = comma ? size_t(comma - p) : size_t(end - p);
        unsigned v = 0;
        if (!parse_u32_span(p, len, v, max_value) || v == 0) {
            out.clear();
            return false;
        }
        out.push_back(v);
        if (!comma) return true;
        p = comma + 1;
        if (p == end) {
            out.clear();
            return false;
        }
    }
    out.clear();
    return false;
}

bool parse_options(int argc, char **argv, Options &opts) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            usage(argv[0]);
            std::exit(0);
        }
        if (i + 1 >= argc) {
            std::fprintf(stderr, "missing value for %s\n", arg.c_str());
            return false;
        }
        const char *val = argv[++i];
        if (arg == "--m") {
            if (!parse_list(val, opts.ms, 65535)) {
                std::fprintf(stderr, "bad --m list\n");
                return false;
            }
        } else if (arg == "--n") {
            if (!parse_list(val, opts.ns, HM_CONTEXT_MAX)) {
                std::fprintf(stderr, "bad --n list\n");
                return false;
            }
        } else if (arg == "--reps") {
            if (!parse_u32(val, opts.reps, 10000) || opts.reps == 0) {
                std::fprintf(stderr, "bad --reps\n");
                return false;
            }
        } else if (arg == "--warmup") {
            if (!parse_u32(val, opts.warmup, 10000)) {
                std::fprintf(stderr, "bad --warmup\n");
                return false;
            }
        } else if (arg == "--flush-mb") {
            unsigned v = 0;
            if (!parse_u32(val, v, 1000000)) {
                std::fprintf(stderr, "bad --flush-mb\n");
                return false;
            }
            if (v > kMaxFlushMb) {
                std::fprintf(stderr, "flush-mb %u capped to %u\n", v, kMaxFlushMb);
                v = kMaxFlushMb;
            }
            opts.flush_mb = v;
        } else {
            std::fprintf(stderr, "unknown option %s\n", arg.c_str());
            return false;
        }
    }
    return true;
}

float median(std::vector<float> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    if (n == 0) return 0.0f;
    if (n & 1) return v[n / 2];
    return 0.5f * (v[n / 2 - 1] + v[n / 2]);
}
float min_value(const std::vector<float> &v) {
    return v.empty() ? 0.0f : *std::min_element(v.begin(), v.end());
}
float max_value(const std::vector<float> &v) {
    return v.empty() ? 0.0f : *std::max_element(v.begin(), v.end());
}

double top_s(unsigned m, unsigned n, float ms) {
    if (!(ms > 0.0f)) return 0.0;
    const double ops = double(m) * double(n) * 32.0 * 256.0;
    return ops / (double(ms) * 1e-3) / 1e12;
}

struct ShapePeaks {
    size_t upload_fixture;
    size_t parity_after_release;
    size_t timing_upload;
    size_t timing_after_release;
};

// Four simultaneous lifetimes (host+device payload, exact capacities):
//   I = q + weights + lengths + keys = 2308*m + 68*n, L = 4*m,
//   W = 4*(n + ceil(n/8)), F = max(16, flush_bytes) + 4 (flush + sink).
inline ShapePeaks shape_peaks(unsigned m, unsigned n, unsigned flush_mb) {
    const size_t I = size_t(2308) * m + size_t(68) * n;
    const size_t L = size_t(4) * m;
    const size_t blocks = (size_t(n) + 7) / 8;
    const size_t W = 4 * (size_t(n) + blocks);
    const size_t flush = size_t(flush_mb) * 1024 * 1024;
    const size_t F = std::max<size_t>(16, flush) + 4;
    const size_t chunk = (size_t(1) << 18) * sizeof(uint32_t);
    const size_t rows = std::min<size_t>(m, 32);
    return {
        2 * I + L,
        I + L + 12 + W * (size_t(m) + rows) + chunk,
        2 * I + L + F,
        I + L + 12 + W * size_t(m) + F,
    };
}

inline bool fits_budget_peak(size_t peak) { return peak < kMemLimit; }

// Strict pre-check of the maximum tracked peak before allocating a shape.
bool precheck_shape(unsigned m, unsigned n, unsigned flush_mb, size_t &peak_out) {
    const ShapePeaks p = shape_peaks(m, n, flush_mb);
    peak_out = std::max(std::max(p.upload_fixture, p.parity_after_release),
                        std::max(p.timing_upload, p.timing_after_release));
    return fits_budget_peak(peak_out);
}

bool validate_requested_shapes(const Options &opts, unsigned &bad_m, unsigned &bad_n,
                               size_t &peak_out) {
    for (unsigned m : opts.ms) {
        for (unsigned n : opts.ns) {
            size_t plan = 0;
            if (!precheck_shape(m, n, opts.flush_mb, plan)) {
                bad_m = m;
                bad_n = n;
                peak_out = plan;
                return false;
            }
        }
    }
    return true;
}

bool run_sweep_parity(const Options &opts, MemTracker &mem, hipStream_t stream) {
    for (unsigned m : opts.ms) {
        for (unsigned n : opts.ns) {
            size_t plan = 0;
            if (!precheck_shape(m, n, opts.flush_mb, plan)) {
                std::fprintf(stderr, "SIZE_BUDGET FAIL M=%u N=%u estimated=%zu limit=%zu\n", m, n,
                             plan, kMemLimit);
                return false;
            }
            Fixture f(mem, m, n, false);
            f.fill_flat(u64(m) * 0x9e3779b97f4a7c15ull ^ (u64(n) << 13) ^ 0xabcdu,
                        kScalesModerate);
            if (!f.ok) return false;
            DeviceInputs in;
            if (!in.upload(f, mem, stream)) return false;
            // Release the large host key buffer before allocating parity outputs.
            f.release_all();
            const unsigned blocks = (n + 7) / 8;
            DevBuf<float> d_logits;
            DevBuf<uint32_t> d_maxima, d_err_a, d_err_b, d_err_c;
            if (!d_logits.alloc(mem, size_t(m) * n) ||
                !d_maxima.alloc(mem, size_t(m) * blocks) || !d_err_a.alloc(mem, 1) ||
                !d_err_b.alloc(mem, 1) || !d_err_c.alloc(mem, 1))
                return false;
            hm_index base = in.p;
            base.logits = d_logits.p;
            const bool ok = parity_shape(
                base, m, n, d_maxima, d_err_a, d_err_b, d_err_c, stream, mem,
                [&](unsigned row0, unsigned rows, uint32_t err, const uint32_t *hl,
                    const uint32_t *hm) {
                    return validate_slice("shape", row0, rows, n, blocks, err, HM_OK, true,
                                          in.host_lengths.ptr() + row0, hl, hm);
                });
            if (!ok) {
                std::fprintf(stderr, "PARITY FAIL shape M=%u N=%u\n", m, n);
                return false;
            }
            std::printf("PARITY shape M=%u N=%u n=%u m=%u err=0 ok\n", m, n, n, m);
        }
    }
    return true;
}

struct ShapeCase {
    unsigned m, n;
};
constexpr ShapeCase kUnslicedShapes[] = {{33, 131}, {64, 4096}};

// Full-grid (p.m unrebased, every arm grid.y >= 2) legacy/v2/v3 parity.
bool run_unsliced_case(unsigned m, unsigned n, MemTracker &mem, hipStream_t stream) {
    const unsigned blocks = (n + 7) / 8;
    const Grid g16 = tile_grid(m, n);
    const Grid g32 = tile_grid_v3(m, n);
    if (g16.y < 2 || g32.y < 2 || g32.y != (m + 31u) / 32u) {
        std::fprintf(stderr, "UNSLICED FAIL M=%u N=%u: grid legacy.y=%u v3.y=%u\n", m, n, g16.y,
                     g32.y);
        return false;
    }
    for (int arm = 0; arm < 2; ++arm) {
        const Grid g = arm == 0 ? g16 : g32;
        const unsigned tile = arm == 0 ? 16u : 32u;
        unsigned covered = 0;
        for (unsigned by = 0; by < g.y; ++by) {
            const RowBlock rb = arm == 0 ? row_block(by, m) : row_block_v3(by, m);
            if (rb.first != by * tile || rb.rows == 0 || rb.rows > tile) {
                std::fprintf(stderr, "UNSLICED FAIL M=%u N=%u: bad arm%d row block %u\n", m, n,
                             arm, by);
                return false;
            }
            covered += rb.rows;
        }
        if (covered != m) {
            std::fprintf(stderr, "UNSLICED FAIL M=%u N=%u: arm%d covered=%u\n", m, n, arm,
                         covered);
            return false;
        }
    }
    Fixture f(mem, m, n, false);
    f.fill_flat(u64(m) * 0x9e3779b97f4a7c15ull ^ (u64(n) << 13) ^ 0x5c1dull, kScalesModerate);
    if (!f.ok) return false;
    DeviceInputs in;
    if (!in.upload(f, mem, stream)) return false;
    f.release_all();
    const size_t logit_words = size_t(m) * n;
    const size_t maxima_words = size_t(m) * blocks;
    DevBuf<float> la, lb, lc;
    DevBuf<uint32_t> ma, mb, mc, ea, eb, ec;
    if (!la.alloc(mem, logit_words) || !ma.alloc(mem, maxima_words) ||
        !lb.alloc(mem, logit_words) || !mb.alloc(mem, maxima_words) ||
        !lc.alloc(mem, logit_words) || !mc.alloc(mem, maxima_words) || !ea.alloc(mem, 1) ||
        !eb.alloc(mem, 1) || !ec.alloc(mem, 1))
        return false;
    hm_index pa = in.p;
    pa.logits = la.p;
    hm_index pb = in.p;
    pb.logits = lb.p;
    hm_index pc = in.p;
    pc.logits = lc.p;
    auto poison_and_launch = [&](int arm, float *l, uint32_t *mx, uint32_t *e, uint8_t fill,
                                 hm_index &p) {
        const char *tag = arm == 0 ? "legacy" : arm == 1 ? "v2" : "v3";
        if (!check_hip(hipMemsetAsync(l, fill, logit_words * 4, stream), tag) ||
            !check_hip(hipMemsetAsync(mx, fill, maxima_words * 4, stream), tag) ||
            !check_hip(hipMemsetAsync(e, 0, sizeof(uint32_t), stream), tag))
            return false;
        const bool ok = arm == 0 ? launch_arm_a(p, mx, e, stream)
                                 : arm == 1 ? launch_arm_b(p, mx, e, stream)
                                            : launch_arm_c(p, mx, e, stream);
        return ok && check_hip(hipStreamSynchronize(stream), "sync unsliced arm");
    };
    if (!poison_and_launch(0, la.p, ma.p, ea.p, kPoisonA, pa) ||
        !poison_and_launch(1, lb.p, mb.p, eb.p, kPoisonB, pb) ||
        !poison_and_launch(2, lc.p, mc.p, ec.p, kPoisonB, pc))
        return false;
    uint32_t err_a = 0, err_b = 0, err_c = 0;
    if (!check_hip(hipMemcpy(&err_a, ea.p, sizeof(uint32_t), hipMemcpyDeviceToHost),
                   "read unsliced err A") ||
        !check_hip(hipMemcpy(&err_b, eb.p, sizeof(uint32_t), hipMemcpyDeviceToHost),
                   "read unsliced err B") ||
        !check_hip(hipMemcpy(&err_c, ec.p, sizeof(uint32_t), hipMemcpyDeviceToHost),
                   "read unsliced err C"))
        return false;
    if (err_a != HM_OK || err_a != err_b || err_a != err_c) {
        std::fprintf(stderr, "UNSLICED PARITY FAIL M=%u N=%u: err legacy=%u v2=%u v3=%u\n", m, n,
                     err_a, err_b, err_c);
        return false;
    }
    HostBuf<uint32_t> ha_logits, hb_logits, hc_logits, ha_max, hb_max, hc_max;
    if (!ha_logits.alloc(mem, logit_words) || !hb_logits.alloc(mem, logit_words) ||
        !hc_logits.alloc(mem, logit_words) || !ha_max.alloc(mem, maxima_words) ||
        !hb_max.alloc(mem, maxima_words) || !hc_max.alloc(mem, maxima_words))
        return false;
    if (!check_hip(hipMemcpy(ha_logits.ptr(), la.p, logit_words * 4, hipMemcpyDeviceToHost),
                   "read unsliced A logits") ||
        !check_hip(hipMemcpy(ha_max.ptr(), ma.p, maxima_words * 4, hipMemcpyDeviceToHost),
                   "read unsliced A maxima") ||
        !check_hip(hipMemcpy(hb_logits.ptr(), lb.p, logit_words * 4, hipMemcpyDeviceToHost),
                   "read unsliced B logits") ||
        !check_hip(hipMemcpy(hb_max.ptr(), mb.p, maxima_words * 4, hipMemcpyDeviceToHost),
                   "read unsliced B maxima") ||
        !check_hip(hipMemcpy(hc_logits.ptr(), lc.p, logit_words * 4, hipMemcpyDeviceToHost),
                   "read unsliced C logits") ||
        !check_hip(hipMemcpy(hc_max.ptr(), mc.p, maxima_words * 4, hipMemcpyDeviceToHost),
                   "read unsliced C maxima"))
        return false;
    if (!parity_words_match(ha_logits.ptr(), hb_logits.ptr(), logit_words) ||
        !parity_words_match(ha_max.ptr(), hb_max.ptr(), maxima_words) ||
        !parity_words_match(ha_logits.ptr(), hc_logits.ptr(), logit_words) ||
        !parity_words_match(ha_max.ptr(), hc_max.ptr(), maxima_words)) {
        std::fprintf(stderr, "UNSLICED PARITY FAIL M=%u N=%u: 3-way word mismatch\n", m, n);
        return false;
    }
    if (!validate_slice("unsliced_a", 0, m, n, blocks, err_a, HM_OK, true,
                        in.host_lengths.ptr(), ha_logits.ptr(), ha_max.ptr()) ||
        !validate_slice("unsliced_b", 0, m, n, blocks, err_b, HM_OK, true,
                        in.host_lengths.ptr(), hb_logits.ptr(), hb_max.ptr()) ||
        !validate_slice("unsliced_c", 0, m, n, blocks, err_c, HM_OK, true,
                        in.host_lengths.ptr(), hc_logits.ptr(), hc_max.ptr()))
        return false;
    std::printf("PARITY unsliced M=%u N=%u grid_legacy=(%u,%u) grid_v3=(%u,%u) rows_m=%u err=%u "
                "ok\n",
                m, n, g16.x, g16.y, g32.x, g32.y, m, err_a);
    return true;
}

bool run_unsliced_parity(MemTracker &mem, hipStream_t stream) {
    for (const ShapeCase &sc : kUnslicedShapes)
        if (!run_unsliced_case(sc.m, sc.n, mem, stream)) return false;
    return true;
}

bool timed_call(int arm, const hm_index &p, unsigned *maxima, unsigned *err, hipStream_t stream,
                const uint4 *flush, size_t flush_words, uint32_t *sink, hipEvent_t begin,
                hipEvent_t end, float &ms) {
    if (!launch_flush(flush, flush_words, sink, stream)) return false;
    if (!check_hip(hipEventRecord(begin, stream), "record begin")) return false;
    const bool ok = arm == 0 ? launch_arm_a(p, maxima, err, stream)
                             : arm == 1 ? launch_arm_b(p, maxima, err, stream)
                                        : launch_arm_c(p, maxima, err, stream);
    if (!ok) return false;
    if (!check_hip(hipEventRecord(end, stream), "record end")) return false;
    if (!check_hip(hipEventSynchronize(end), "event sync")) return false;
    if (!check_hip(hipEventElapsedTime(&ms, begin, end), "elapsed")) return false;
    return ms > 0.0f && std::isfinite(ms);
}

bool run_timing(const Options &opts, MemTracker &mem, hipStream_t stream, double &min_speedup,
                double &geomean_speedup, double &geomean_legacy) {
    const size_t flush_bytes = size_t(opts.flush_mb) * 1024 * 1024;
    const size_t flush_words = flush_bytes / sizeof(uint4);
    DevBuf<uint4> d_flush;
    DevBuf<uint32_t> d_sink;
    if (!d_flush.alloc(mem, std::max<size_t>(flush_words, 1)) ||
        !d_sink.alloc(mem, 1))
        return false;
    if (!check_hip(hipMemsetAsync(d_flush.p, kPoisonA, d_flush.bytes, stream), "poison flush") ||
        !check_hip(hipMemsetAsync(d_sink.p, 0, sizeof(uint32_t), stream), "zero sink") ||
        !check_hip(hipStreamSynchronize(stream), "sync setup"))
        return false;
    EventGuard begin, end;
    if (!begin.create() || !end.create()) return false;

    min_speedup = 1e30;
    double log_sum = 0.0;
    double log_legacy = 0.0;
    size_t shape_count = 0;
    for (unsigned m : opts.ms) {
        for (unsigned n : opts.ns) {
            size_t plan = 0;
            if (!precheck_shape(m, n, opts.flush_mb, plan)) {
                std::fprintf(stderr, "SIZE_BUDGET FAIL M=%u N=%u estimated=%zu limit=%zu\n", m, n,
                             plan, kMemLimit);
                return false;
            }
            Fixture f(mem, m, n, false);
            f.fill_flat(u64(m) * 0x9e3779b97f4a7c15ull ^ (u64(n) << 13) ^ 0xabcdu,
                        kScalesModerate);
            if (!f.ok) return false;
            DeviceInputs in;
            if (!in.upload(f, mem, stream)) return false;
            f.release_all();
            const unsigned blocks = (n + 7) / 8;
            DevBuf<float> d_logits;
            DevBuf<uint32_t> d_maxima, d_err_a, d_err_b, d_err_c;
            if (!d_logits.alloc(mem, size_t(m) * n) ||
                !d_maxima.alloc(mem, size_t(m) * blocks) || !d_err_a.alloc(mem, 1) ||
                !d_err_b.alloc(mem, 1) || !d_err_c.alloc(mem, 1))
                return false;
            uint32_t *errs[3] = {d_err_a.p, d_err_b.p, d_err_c.p};
            hm_index p = in.p;
            p.logits = d_logits.p;
            for (int arm = 0; arm < 3; ++arm)
                if (!check_hip(hipMemsetAsync(errs[arm], 0, sizeof(uint32_t), stream),
                               "zero err"))
                    return false;
            for (unsigned w = 0; w < opts.warmup; ++w) {
                for (int arm = 0; arm < 3; ++arm) {
                    if (!launch_flush(d_flush.p, flush_words, d_sink.p, stream) ||
                        !(arm == 0 ? launch_arm_a(p, d_maxima.p, errs[0], stream)
                          : arm == 1 ? launch_arm_b(p, d_maxima.p, errs[1], stream)
                                     : launch_arm_c(p, d_maxima.p, errs[2], stream)) ||
                        !check_hip(hipStreamSynchronize(stream), "warmup sync"))
                        return false;
                }
            }
            std::vector<float> ta(opts.reps), tb(opts.reps), tc(opts.reps);
            std::vector<float> *t[3] = {&ta, &tb, &tc};
            for (unsigned rep = 0; rep < opts.reps; ++rep) {
                for (int k = 0; k < 3; ++k) {
                    const int arm = (static_cast<int>(rep % 3u) + k) % 3;
                    if (!timed_call(arm, p, d_maxima.p, errs[arm], stream, d_flush.p, flush_words,
                                    d_sink.p, begin.ev, end.ev, (*t[arm])[rep]))
                        return false;
                }
            }
            uint32_t ea = 0, eb = 0, ec = 0;
            if (!check_hip(hipMemcpy(&ea, d_err_a.p, sizeof(uint32_t), hipMemcpyDeviceToHost), "err A") ||
                !check_hip(hipMemcpy(&eb, d_err_b.p, sizeof(uint32_t), hipMemcpyDeviceToHost), "err B") ||
                !check_hip(hipMemcpy(&ec, d_err_c.p, sizeof(uint32_t), hipMemcpyDeviceToHost), "err C"))
                return false;
            const float med_a = median(ta), med_b = median(tb), med_c = median(tc);
            const double speedup = med_b / double(med_c);
            const double speedup_legacy = med_a / double(med_c);
            if (!(med_a > 0.0f && med_b > 0.0f && med_c > 0.0f) || ea != 0 || eb != 0 ||
                ec != 0) {
                std::fprintf(stderr, "RESULT FAIL M=%u N=%u ea=%u eb=%u ec=%u\n", m, n, ea, eb,
                             ec);
                return false;
            }
            std::printf(
                "RESULT M=%u N=%u legacy_ms=%.6f v2_ms=%.6f v3_ms=%.6f v3_vs_v2=%.3f "
                "v3_vs_legacy=%.3f legacy_TOP_s=%.3f v2_TOP_s=%.3f v3_TOP_s=%.3f "
                "legacy_min=%.6f legacy_max=%.6f v2_min=%.6f v2_max=%.6f v3_min=%.6f "
                "v3_max=%.6f correct=1\n",
                m, n, med_a, med_b, med_c, speedup, speedup_legacy, top_s(m, n, med_a),
                top_s(m, n, med_b), top_s(m, n, med_c), min_value(ta), max_value(ta),
                min_value(tb), max_value(tb), min_value(tc), max_value(tc));
            if (speedup < min_speedup) min_speedup = speedup;
            log_sum += std::log(speedup);
            log_legacy += std::log(speedup_legacy);
            ++shape_count;
        }
    }
    geomean_speedup = shape_count ? std::exp(log_sum / double(shape_count)) : 0.0;
    geomean_legacy = shape_count ? std::exp(log_legacy / double(shape_count)) : 0.0;
    return true;
}

} // namespace idx16_bench

#ifndef IDX16_BENCH_NO_MAIN
int main(int argc, char **argv) {
    using namespace idx16_bench;
    Options opts;
    if (!parse_options(argc, argv, opts)) {
        usage(argv[0]);
        return 2;
    }
    unsigned bad_m = 0, bad_n = 0;
    size_t bad_peak = 0;
    if (!validate_requested_shapes(opts, bad_m, bad_n, bad_peak)) {
        std::fprintf(stderr, "SIZE_BUDGET FAIL M=%u N=%u estimated=%zu limit=%zu\n", bad_m, bad_n,
                     bad_peak, kMemLimit);
        return 1;
    }
    MemTracker mem;
    StreamGuard stream_guard;
    if (!stream_guard.create()) return 1;
    if (!run_edge_suite(mem, stream_guard.stream)) {
        std::fprintf(stderr, "edge parity suite failed\n");
        return 1;
    }
    if (!run_unsliced_parity(mem, stream_guard.stream)) {
        std::fprintf(stderr, "unsliced parity failed\n");
        return 1;
    }
    if (!run_sweep_parity(opts, mem, stream_guard.stream)) {
        std::fprintf(stderr, "sweep parity failed\n");
        return 1;
    }
    double min_speedup = 0.0, geomean_speedup = 0.0, geomean_legacy = 0.0;
    if (!run_timing(opts, mem, stream_guard.stream, min_speedup, geomean_speedup,
                    geomean_legacy)) {
        std::fprintf(stderr, "timing failed\n");
        return 1;
    }
    stream_guard.release();
    const bool budget_ok = mem.peak < kMemLimit;
    const bool speed_ok = min_speedup >= 1.0 && geomean_legacy >= 1.0;
    const bool cleanup_ok = hip_cleanup_errors() == 0;
    const bool pass = final_pass(budget_ok, speed_ok);
    if (!cleanup_ok)
        std::fprintf(stderr, "HIP_CLEANUP FAIL count=%d\n", hip_cleanup_errors());
    std::printf("SIZE_BUDGET peak_mib=%.3f limit_mib=%.3f %s\n",
                double(mem.peak) / (1024.0 * 1024.0), double(kMemLimit) / (1024.0 * 1024.0),
                budget_ok ? "PASS" : "FAIL");
    std::printf("BENCH_SUMMARY shapes=%zu parity=PASS budget=%s min_v3_vs_v2=%.3f "
                "geomean_v3_vs_v2=%.3f geomean_v3_vs_legacy=%.3f verdict=%s\n",
                opts.ms.size() * opts.ns.size(), budget_ok ? "PASS" : "FAIL", min_speedup,
                geomean_speedup, geomean_legacy, pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
#endif
