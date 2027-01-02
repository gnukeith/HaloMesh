// Standalone gfx1151 microbench for Routed U2 W2 BM64
// (grouped_project<false,false,64,Panel::padded>).
//
//   Arm A: verbatim stock scheduler, a[4]+weights[4] = 35,072 B -> 3 CTAs/WGP.
//   Arm B: 3-stage XOR-swizzled cut, a[3]+weights[3] = 26,112 B -> 5 CTAs/WGP
//          (+66.7% waves/SIMD), 15 vs 11 barriers per 24-block CTA.
//
// Build on a dev machine (never on cluster compute nodes):
//   hipcc --offload-arch=gfx1151 -std=c++20 -O3 w2_bm64_v2_bench.hip -o w2_bm64_v2_bench
// Run:
//   ./w2_bm64_v2_bench --reps 10 --warmup 2 --flush-mb 64
//
// Shapes: M in {1024,2048,4096} token rows (6*M routed rows), hidden=768
// (24 K32 blocks), p.k=5120 (80 col CTAs), E=384, TopK=6, balanced+skewed.
// Output slots are folded into 4096-row batches per launch; total CTAs/rows/
// weight reads equal the unbatched grid. Budget: all HostBuf/DevBuf reserve
// before allocating; pre-check = max over sequential shapes + persistent.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace w2bench {

using u8 = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using hm_bf16 = uint16_t;

struct hm_exceptions {
    u32 mask, base;
};
struct hm_scales2 {
    const u32 *codes;
    u32 lut;
    const u32 *pages;
    const hm_exceptions *exceptions;
    const u8 *values;
};
struct hm_weights_u2 {
    const u8 *data;
    hm_scales2 scales;
};
struct hm_expert_u2 {
    hm_weights_u2 w1, w3, w2;
};
struct ExpertTile {
    u32 id, begin, rows;
};
struct BenchParams {
    u32 k, hidden;
    hm_bf16 *out;       // [kOutRows, k]
    const hm_bf16 *mid; // [rows*hidden], pos-indexed
    const float *mid_scale; // [rows*blocks]
    const u32 *jobs;    // [rows] -> batch-local out row
    const ExpertTile *tiles;
    const u32 *count;
    const hm_expert_u2 *routed;
};

// formats.hpp / packed.hpp / common.hpp / linear.hip mirrors.
__host__ __device__ __forceinline__ u32 bits_of(float x) {
    u32 u;
    __builtin_memcpy(&u, &x, 4);
    return u;
}
__host__ __device__ __forceinline__ float real_of(u32 u) {
    float x;
    __builtin_memcpy(&x, &u, 4);
    return x;
}
__host__ __device__ __forceinline__ float expand_bf(u16 b) { return real_of(u32(b) << 16); }
__host__ __device__ __forceinline__ u16 bf16(float f) {
    u32 u = bits_of(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0;
    return u16((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
__host__ __device__ __forceinline__ float scale_u8(u8 s) {
    if (s == 255) return real_of(0x7fc00000u);
    return real_of(s ? u32(s) << 23 : 0x00400000u);
}
#ifdef __HIP_DEVICE_COMPILE__
__host__ __device__ __forceinline__ unsigned perm4(unsigned hi, unsigned lo, unsigned mask) {
    return __builtin_amdgcn_perm(hi, lo, mask);
}
#else
__host__ __device__ __forceinline__ unsigned perm4(unsigned hi, unsigned lo, unsigned mask) {
    unsigned out = 0;
    for (int j = 0; j < 32; j += 8) {
        unsigned i = (mask >> j) & 255;
        if (i < 8) out |= (((i < 4 ? lo : hi) >> (8 * (i % 4))) & 255) << j;
    }
    return out;
}
#endif
struct BfPairs {
    unsigned lo, hi;
};
template <bool Upper = false, bool IntegerDot = false>
__host__ __device__ __forceinline__ BfPairs fp4_bf16(unsigned code) {
    unsigned u = perm4(code >> 4, code, Upper ? 0x07030602u : 0x05010400u);
    unsigned mag = u & 0x07070707u;
    unsigned lo = perm4(0xc0804000u, 0xc0800000u, mag);
    unsigned hi = perm4(IntegerDot ? 0x45454545u : 0x40404040u,
                        IntegerDot ? 0x44444400u : 0x3f3f3f00u, mag) |
                  ((u & 0x08080808u) << 4);
    return {perm4(hi, lo, 0x05010400u), perm4(hi, lo, 0x07030602u)};
}
__host__ __device__ __forceinline__ u16 round_e4m3(float x) {
    float mag = fabsf(x);
    unsigned exponent = bits_of(fmaxf(mag, 0x1p-6f)) & 0x7f800000u;
    float bias = real_of(exponent + (20u << 23));
    return u16((bits_of((mag + bias) - bias) | (bits_of(x) & 0x80000000u)) >> 16);
}
__host__ __device__ __forceinline__ float activation_scale(float peak) {
    return real_of(u32(((bits_of(peak) + 0x1fffffu) & 0x7f800000u) - (8u << 23)));
}
__host__ __device__ __forceinline__ float inverse_activation_scale(float s) {
    return real_of((254u << 23) - bits_of(s));
}
__host__ __device__ __forceinline__ float mx_group_scale(float sx) { return sx * 0x1p-10f; }
__device__ __forceinline__ void reject_dev(unsigned *err, unsigned code = 3u) {
    atomicCAS(err, 0u, code);
}
template <class T> __device__ __forceinline__ T load(const void *p) {
    T v;
    __builtin_memcpy(&v, __builtin_assume_aligned(p, alignof(T)), sizeof(v));
    return v;
}
__device__ __forceinline__ void sync_lds() { __work_group_barrier(__CLK_LOCAL_MEM_FENCE); }

__host__ __device__ __forceinline__ u8 unpack_scale2(hm_scales2 s, size_t i, unsigned word) {
    unsigned code = word >> (2 * (i % 16)) & 3;
    u8 raw = u8(s.lut >> (code * 8));
    if (!s.pages) return raw;
    const hm_exceptions &e = s.exceptions[s.pages[i / 1024] + i / 32 % 32];
    unsigned bit = 1u << (i % 32);
    if (!(e.mask & bit)) return raw;
    size_t pos = size_t(e.base) + __builtin_popcount(e.mask & (bit - 1));
    return s.values[pos];
}

// common.hpp BfTile + Tile64/ActTile + cut W2Stage/W2Act.
__host__ __device__ __forceinline__ unsigned strip_row(unsigned row, unsigned strip) {
    return row ^ (2u * strip);
}
__host__ __device__ __forceinline__ unsigned cut_row(unsigned row, unsigned strip, unsigned b) {
    return strip_row(row, strip) ^ (2u * b);
}
__host__ __device__ __forceinline__ unsigned cut_scale(unsigned c, unsigned b) {
    return c ^ (8u * b);
}
using Strip = unsigned short __attribute__((ext_vector_type(8)));
using Eight = Strip;
using BfFragment = short __attribute__((ext_vector_type(16)));
using Fragment = BfFragment;
using Acc = float __attribute__((ext_vector_type(8)));
struct BfTile64 {
    struct Halves {
        Strip lo, hi;
    };
    Strip strip[4][64];
    __device__ void put_strip(unsigned r, unsigned j, Strip v) { strip[j][strip_row(r, j)] = v; }
    __device__ void put(unsigned r, unsigned half, BfFragment f) {
        auto v = __builtin_bit_cast(Halves, f);
        strip[2 * half][strip_row(r, 2 * half)] = v.lo;
        strip[2 * half + 1][strip_row(r, 2 * half + 1)] = v.hi;
    }
    __device__ BfFragment get(unsigned r, unsigned half) const {
        unsigned j = 2 * half;
        Halves v{strip[j][strip_row(r, j)], strip[j + 1][strip_row(r, j + 1)]};
        return __builtin_bit_cast(BfFragment, v);
    }
};
struct Tile64 {
    BfTile64 data;
    float scale[64];
    unsigned padding[8];
};
struct ActTile {
    BfTile64 data;
    float scale[2][32];
    unsigned padding[8];
};
struct W2Stage {
    BfTile64 data;
    float scale[64];
};
struct W2Act {
    BfTile64 data;
    float scale[2][32];
};
static_assert(sizeof(Tile64) == 4384 && sizeof(ActTile) == 4384);
static_assert(sizeof(W2Stage) == 4352 && sizeof(W2Act) == 4352);

__device__ __forceinline__ void w2_put(W2Stage &w, unsigned c, unsigned half, Fragment f,
                                        unsigned b) {
    auto v = __builtin_bit_cast(BfTile64::Halves, f);
    w.data.strip[2 * half][cut_row(c, 2 * half, b)] = v.lo;
    w.data.strip[2 * half + 1][cut_row(c, 2 * half + 1, b)] = v.hi;
}
__device__ __forceinline__ void w2_put_act(W2Act &a, unsigned row, unsigned strip, Eight v,
                                            unsigned b) {
    a.data.strip[strip][cut_row(row, strip, b)] = v;
}
__device__ __forceinline__ Fragment w2_get(const BfTile64 &d, unsigned r, unsigned half,
                                            unsigned b) {
    unsigned j = 2 * half;
    BfTile64::Halves v{d.strip[j][cut_row(r, j, b)], d.strip[j + 1][cut_row(r, j + 1, b)]};
    return __builtin_bit_cast(Fragment, v);
}

template <unsigned Lanes> struct WeightPanel {
    static constexpr unsigned depth = Lanes;
    unsigned block, half;
    __device__ __forceinline__ explicit WeightPanel(unsigned t) : block(t % Lanes), half(0) {}
};
struct WeightLoad {
    uint4 data;
    unsigned code;
};
__device__ __forceinline__ WeightLoad fetch_weight(hm_weights_u2 w, unsigned c, unsigned n,
                                                   unsigned blocks, unsigned z) {
    WeightPanel<4> pos(threadIdx.x);
    unsigned b = z + pos.block;
    if (c >= n || b >= blocks) return WeightLoad{};
    size_t i = size_t(c) * blocks + b;
    return WeightLoad{load<uint4>(w.data + 16 * i), w.scales.codes[i / 16]};
}
__device__ __forceinline__ Fragment decode_weight_fp4_int(uint2 packed) {
    BfPairs pairs[4] = {fp4_bf16<false, true>(packed.x), fp4_bf16<true, true>(packed.x),
                        fp4_bf16<false, true>(packed.y), fp4_bf16<true, true>(packed.y)};
    return __builtin_bit_cast(Fragment, pairs);
}
__device__ __forceinline__ void stage_stock(Tile64 *panel, unsigned c, WeightLoad v,
                                             unsigned *err) {
    unsigned slot = threadIdx.x % 4;
    auto &t = panel[slot];
    if (v.code == 255) reject_dev(err);
    t.scale[c] = scale_u8(u8(v.code));
    t.data.put(c, 0, decode_weight_fp4_int(uint2{v.data.x, v.data.y}));
    t.data.put(c, 1, decode_weight_fp4_int(uint2{v.data.z, v.data.w}));
}
__device__ __forceinline__ void store_bf16(hm_bf16 *y, size_t i, float v, unsigned *err) {
    if (!isfinite(v)) reject_dev(err);
    u16 b = bf16(v);
    if ((b & 0x7f80u) == 0x7f80u) reject_dev(err);
    y[i] = b;
}

// One CTA = one (tile, 64-col block). Cut=false is verbatim stock W2 BM64.
template <bool Cut>
__global__ __launch_bounds__(256) void w2_kernel(BenchParams p, unsigned *err) {
    const u32 count = *p.count;
    if (!count || blockIdx.y >= count) return;
    const ExpertTile tile = p.tiles[blockIdx.y];
    const hm_expert_u2 &w = p.routed[tile.id];
    const unsigned t = threadIdx.x;
    const unsigned start = 64u * blockIdx.x;
    const unsigned lane = t % 16, half = t / 16 % 2, wave = t / 32;
    const unsigned row = t / 4, strip = t % 4;
    const unsigned base = (wave / 2) * 16, bc = (wave % 2) * 32;
    const unsigned col = start + bc;
    const unsigned n = p.k, blocks = p.hidden / 32;
    const hm_bf16 *input = p.mid;
    const float *scales = p.mid_scale;
    const size_t src = tile.begin + row;
    const unsigned wc = t / 4, slot = t % 4;

    if constexpr (!Cut) {
        __shared__ ActTile a[4];
        __shared__ Tile64 weights[4];
        Acc result[2]{};
        WeightLoad next_w;
        auto fetch = [&](unsigned z) {
            next_w = fetch_weight(w.w2, start + wc, n, blocks, z);
        };
        fetch(0);
        for (unsigned z = 0; z < blocks; z += 4) {
            Eight next_x[4];
            float next_scale[4];
#pragma unroll
            for (unsigned b = 0; b < 4; ++b) {
                bool valid = row < tile.rows && z + b < blocks;
                size_t i = src * blocks + z + b;
                next_x[b] = valid ? load<Eight>(input + i * 32 + 8 * strip) : Eight{};
                next_scale[b] = valid ? scales[i] : 0.f;
            }
            if (z) sync_lds();
            auto v = next_w;
            unsigned bslot = z + slot;
            size_t idx = size_t(start + wc) * blocks + bslot;
            if (start + wc < n && bslot < blocks)
                v.code = unpack_scale2(w.w2.scales, idx, v.code);
            stage_stock(weights, wc, v, err);
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (unsigned b = 0; b < 4; ++b) {
                a[b].data.put_strip(row, strip, next_x[b]);
                if (!strip) a[b].scale[row & 1][row >> 1] = next_scale[b];
            }
            sync_lds();
            if (z + 4 < blocks) fetch(z + 4);
            if (base >= tile.rows || col >= n) continue;
#pragma unroll
            for (unsigned b = 0; b < 4; ++b) {
                if (z + b >= blocks) break;
                auto lo = a[b].data.get(base + lane, 0);
                auto hi = a[b].data.get(base + lane, 1);
                const float *sp = &a[b].scale[half][base >> 1];
                float4 s_lo = load<float4>(sp), s_hi = load<float4>(sp + 4);
                Acc sx{s_lo.x, s_lo.y, s_lo.z, s_lo.w, s_hi.x, s_hi.y, s_hi.z, s_hi.w};
                unsigned c0 = bc + lane, c1 = bc + 16 + lane;
                Acc p0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                    lo, weights[b].data.get(c0, 0), Acc{});
                p0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                    hi, weights[b].data.get(c0, 1), p0);
                Acc p1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                    lo, weights[b].data.get(c1, 0), Acc{});
                p1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                    hi, weights[b].data.get(c1, 1), p1);
                float sw0 = weights[b].scale[c0], sw1 = weights[b].scale[c1];
#pragma unroll
                for (unsigned i = 0; i < 8; ++i) {
                    p0[i] = __builtin_rintf(p0[i]);
                    p1[i] = __builtin_rintf(p1[i]);
                }
                Acc s0, s1;
#pragma unroll
                for (unsigned i = 0; i < 8; ++i) {
                    s0[i] = p0[i] * sx[i];
                    s1[i] = p1[i] * sx[i];
                }
#pragma unroll
                for (unsigned i = 0; i < 8; ++i) {
                    result[0][i] = fmaf(s0[i], sw0, result[0][i]);
                    result[1][i] = fmaf(s1[i], sw1, result[1][i]);
                }
            }
        }
        if (col >= n) return;
#pragma unroll
        for (unsigned d = 0; d < 8; ++d) {
            unsigned r = base + 2 * d + half;
            __builtin_amdgcn_sched_barrier(0);
            if (r >= tile.rows) continue;
            size_t row_base = size_t(p.jobs[tile.begin + r]) * n + col + lane;
#pragma unroll
            for (unsigned j = 0; j < 2; ++j)
                if (col + 16 * j + lane < n)
                    store_bf16(p.out, row_base + 16 * j, result[j][d], err);
        }
    } else {
        constexpr unsigned depth = 3;
        __shared__ W2Act a[depth];
        __shared__ W2Stage weights[depth];
        Acc result[2]{};
        WeightLoad next_w;
        auto fetch = [&](unsigned z) {
            if (slot < depth) next_w = fetch_weight(w.w2, start + wc, n, blocks, z);
        };
        fetch(0);
        for (unsigned z = 0; z < blocks; z += depth) {
            Eight next_x[depth];
            float next_scale[depth];
#pragma unroll
            for (unsigned b = 0; b < depth; ++b) {
                bool valid = row < tile.rows && z + b < blocks;
                size_t i = src * blocks + z + b;
                next_x[b] = valid ? load<Eight>(input + i * 32 + 8 * strip) : Eight{};
                next_scale[b] = valid ? scales[i] : 0.f;
            }
            if (z) sync_lds();
            if (slot < depth) {
                auto v = next_w;
                size_t idx = size_t(start + wc) * blocks + z + slot;
                if (start + wc < n && z + slot < blocks)
                    v.code = unpack_scale2(w.w2.scales, idx, v.code);
                if (v.code == 255) reject_dev(err);
                weights[slot].scale[cut_scale(wc, slot)] = scale_u8(u8(v.code));
                w2_put(weights[slot], wc, 0,
                       decode_weight_fp4_int(uint2{v.data.x, v.data.y}), slot);
                w2_put(weights[slot], wc, 1,
                       decode_weight_fp4_int(uint2{v.data.z, v.data.w}), slot);
            }
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (unsigned b = 0; b < depth; ++b) {
                w2_put_act(a[b], row, strip, next_x[b], b);
                if (!strip) a[b].scale[row & 1][row >> 1] = next_scale[b];
            }
            sync_lds();
            if (z + depth < blocks) fetch(z + depth);
            if (base >= tile.rows || col >= n) continue;
#pragma unroll
            for (unsigned b = 0; b < depth; ++b) {
                if (z + b >= blocks) break;
                auto lo = w2_get(a[b].data, base + lane, 0, b);
                auto hi = w2_get(a[b].data, base + lane, 1, b);
                const float *sp = &a[b].scale[half][base >> 1];
                float4 s_lo = load<float4>(sp), s_hi = load<float4>(sp + 4);
                Acc sx{s_lo.x, s_lo.y, s_lo.z, s_lo.w, s_hi.x, s_hi.y, s_hi.z, s_hi.w};
                unsigned c0 = bc + lane, c1 = bc + 16 + lane;
                Acc p0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                    lo, w2_get(weights[b].data, c0, 0, b), Acc{});
                p0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                    hi, w2_get(weights[b].data, c0, 1, b), p0);
                Acc p1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                    lo, w2_get(weights[b].data, c1, 0, b), Acc{});
                p1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                    hi, w2_get(weights[b].data, c1, 1, b), p1);
                float sw0 = weights[b].scale[cut_scale(c0, b)];
                float sw1 = weights[b].scale[cut_scale(c1, b)];
#pragma unroll
                for (unsigned i = 0; i < 8; ++i) {
                    p0[i] = __builtin_rintf(p0[i]);
                    p1[i] = __builtin_rintf(p1[i]);
                }
                Acc s0, s1;
#pragma unroll
                for (unsigned i = 0; i < 8; ++i) {
                    s0[i] = p0[i] * sx[i];
                    s1[i] = p1[i] * sx[i];
                }
#pragma unroll
                for (unsigned i = 0; i < 8; ++i) {
                    result[0][i] = fmaf(s0[i], sw0, result[0][i]);
                    result[1][i] = fmaf(s1[i], sw1, result[1][i]);
                }
            }
        }
        if (col >= n) return;
#pragma unroll
        for (unsigned d = 0; d < 8; ++d) {
            unsigned r = base + 2 * d + half;
            __builtin_amdgcn_sched_barrier(0);
            if (r >= tile.rows) continue;
            size_t row_base = size_t(p.jobs[tile.begin + r]) * n + col + lane;
#pragma unroll
            for (unsigned j = 0; j < 2; ++j)
                if (col + 16 * j + lane < n)
                    store_bf16(p.out, row_base + 16 * j, result[j][d], err);
        }
    }
}

__global__ void flush_kernel(const uint4 *data, unsigned *sink, unsigned n_vec) {
    unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned sum = 0;
    for (unsigned i = tid; i < n_vec; i += gridDim.x * blockDim.x) {
        uint4 v = data[i];
        sum ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (tid < 256) sink[tid] = sum;
}

// Host harness.
constexpr unsigned kK = 5120, kH = 768, kE = 384, kBlocks = kH / 32;
constexpr unsigned kOutRows = 4096, kCompareRows = 256;
constexpr u32 kLut = 0x79787776u;
constexpr size_t kMatrixDataBytes = size_t(kK) * kBlocks * 16;
constexpr size_t kMatrixCodeWords = (size_t(kK) * kBlocks + 15) / 16;
constexpr size_t kMatrixCodeBytes = kMatrixCodeWords * 4;
constexpr size_t kExpertStride = kMatrixDataBytes + kMatrixCodeBytes;
constexpr size_t kMemLimitBytes = 240ull << 20;
constexpr size_t kArenaFillChunk = 1u << 20;

static void fail(const char *msg) {
    std::printf("{\"error\":\"%s\",\"correct\":false}\n", msg);
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
}
static void check(hipError_t st) {
    if (st != hipSuccess) fail(hipGetErrorString(st));
}
static bool parse_u32_strict(const char *s, unsigned lo, unsigned hi, unsigned &out) {
    if (!s || !*s || lo > hi) return false;
    uint64_t v = 0;
    for (const char *p = s; *p; ++p) {
        if (*p < '0' || *p > '9') return false;
        v = v * 10 + unsigned(*p - '0');
        if (v > hi) return false;
    }
    if (v < lo || v > hi) return false;
    out = unsigned(v);
    return true;
}
static void usage(FILE *f) {
    std::fprintf(f,
                 "usage: w2_bm64_v2_bench [--reps N] [--warmup N] [--flush-mb N]\n"
                 "                         [--arena-experts N] [--help]\n"
                 "  --reps N           timed samples per arm (1..1000, default 10)\n"
                 "  --warmup N         warmup pairs per arm (0..100, default 2)\n"
                 "  --flush-mb N       L2 flush buffer MiB (1..1024, default 64)\n"
                 "  --arena-experts N  aliased weight arena experts (1..384, default 20)\n"
                 "  --help             print this help and exit\n");
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }
    u32 u32v() { return u32(next() >> 32); }
    float unit() { return float(u32v() & 0xffffffu) / float(0x1000000u); }
};

// Reserve-before-allocate tracker shared by device and host buffers.
struct MemTracker {
    size_t current = 0, peak = 0, allocations = 0;
    void reserve(size_t bytes, const char *what) {
        if (bytes == 0) fail("zero-size allocation");
        if (current + bytes >= kMemLimitBytes) {
            std::fprintf(stderr,
                         "MemTracker reserve failed for %s: current=%zu + need=%zu >= %zu\n",
                         what, current, bytes, kMemLimitBytes);
            fail("MemTracker pre-check: allocation would reach 240 MiB");
        }
        current += bytes;
        if (current > peak) peak = current;
        ++allocations;
    }
    void release(size_t bytes, const char *what) {
        if (bytes > current) {
            std::fprintf(stderr, "MemTracker underflow for %s\n", what);
            fail("MemTracker release underflow");
        }
        current -= bytes;
    }
};

template <class T> struct DevBuf {
    T *p = nullptr;
    size_t count = 0;
    MemTracker *tracker = nullptr;
    const char *what = "";
    DevBuf() = default;
    DevBuf(MemTracker &tr, size_t n, const char *w) : count(n), tracker(&tr), what(w) {
        tr.reserve(n * sizeof(T), w);
        if (hipMalloc(&p, n * sizeof(T)) != hipSuccess || !p) {
            tr.release(n * sizeof(T), w);
            fail("hipMalloc failed");
        }
    }
    ~DevBuf() {
        if (p) {
            if (hipFree(p) != hipSuccess) fail("hipFree failed");
            tracker->release(count * sizeof(T), what);
        }
    }
    DevBuf(const DevBuf &) = delete;
    DevBuf &operator=(const DevBuf &) = delete;
    DevBuf(DevBuf &&o) noexcept : p(o.p), count(o.count), tracker(o.tracker), what(o.what) {
        o.p = nullptr; o.count = 0; o.tracker = nullptr;
    }
    DevBuf &operator=(DevBuf &&o) noexcept {
        if (this != &o) {
            if (p) {
                if (hipFree(p) != hipSuccess) fail("hipFree failed");
                tracker->release(count * sizeof(T), what);
            }
            p = o.p; count = o.count; tracker = o.tracker; what = o.what;
            o.p = nullptr; o.count = 0; o.tracker = nullptr;
        }
        return *this;
    }
};

template <class T> struct HostBuf {
    T *p = nullptr;
    size_t count = 0;
    MemTracker *tracker = nullptr;
    const char *what = "";
    HostBuf() = default;
    HostBuf(MemTracker &tr, size_t n, const char *w) : count(n), tracker(&tr), what(w) {
        tr.reserve(n * sizeof(T), w);
        p = static_cast<T *>(std::malloc(n * sizeof(T)));
        if (!p) {
            tr.release(n * sizeof(T), w);
            fail("host allocation failed");
        }
        std::memset(p, 0, n * sizeof(T));
    }
    ~HostBuf() {
        if (p) {
            std::free(p);
            tracker->release(count * sizeof(T), what);
        }
    }
    HostBuf(const HostBuf &) = delete;
    HostBuf &operator=(const HostBuf &) = delete;
    HostBuf(HostBuf &&o) noexcept : p(o.p), count(o.count), tracker(o.tracker), what(o.what) {
        o.p = nullptr; o.count = 0; o.tracker = nullptr;
    }
    HostBuf &operator=(HostBuf &&o) noexcept {
        if (this != &o) {
            if (p) {
                std::free(p);
                tracker->release(count * sizeof(T), what);
            }
            p = o.p; count = o.count; tracker = o.tracker; what = o.what;
            o.p = nullptr; o.count = 0; o.tracker = nullptr;
        }
        return *this;
    }
};

u32 slot_expert(unsigned r, unsigned j, bool skewed) {
    if (!skewed) return (6u * r + j) % kE;
    switch (j) {
    case 0: return r % 8;
    case 1: return (r + 3) % 8;
    case 2: return 8 + (r % 64);
    case 3: return 8 + ((r + 17) % 64);
    case 4: return 72 + (r % 312);
    default: return 72 + ((r + 1) % 312);
    }
}
unsigned tile_count_for(unsigned m, bool skewed) {
    std::array<u32, kE> counts{};
    for (unsigned r = 0; r < m; ++r)
        for (unsigned j = 0; j < 6; ++j) ++counts[slot_expert(r, j, skewed)];
    unsigned t = 0;
    for (unsigned e = 0; e < kE; ++e) t += (counts[e] + 63) / 64;
    return t;
}
struct ShapeAllocation {
    size_t out = 0, mid = 0, mid_scale = 0, jobs = 0, tiles = 0, count = 4;
    size_t shape_dev = 0, host_load = 0, parity_host = 0, peak = 0;
};
ShapeAllocation shape_alloc(unsigned m, unsigned tiles, size_t persistent) {
    ShapeAllocation s;
    unsigned rows = 6u * m;
    s.out = size_t(kOutRows) * kK * 2;
    s.mid = size_t(rows) * kH * 2;
    s.mid_scale = size_t(rows) * kBlocks * 4;
    s.jobs = size_t(rows) * 4;
    s.tiles = size_t(tiles) * 12;
    s.shape_dev = s.out + s.mid + s.mid_scale + s.jobs + s.tiles + s.count;
    s.host_load = s.jobs + s.tiles + 64ull * kH * 2 + 64ull * kBlocks * 4;
    s.parity_host = size_t(kOutRows) * kK * 2 + size_t(kCompareRows) * kK * 2;
    s.peak = persistent + s.shape_dev + std::max(s.host_load, s.parity_host);
    return s;
}
struct MemPlan {
    size_t persistent = 0, persistent_peak = 0, shape_peak = 0, peak = 0, slack = 0;
};
MemPlan compute_plan(unsigned arena_experts, unsigned flush_mb) {
    MemPlan p;
    size_t arena = size_t(arena_experts) * kExpertStride;
    size_t table = size_t(kE) * sizeof(hm_expert_u2);
    size_t flush = size_t(flush_mb) << 20;
    p.persistent = arena + table + flush + 256 * 4 + 4;
    p.persistent_peak = std::max(p.persistent,
                                 std::max(arena + kArenaFillChunk, arena + 2 * table));
    p.peak = p.persistent_peak;
    for (unsigned m : {1024u, 2048u, 4096u})
        for (int sk = 0; sk < 2; ++sk) {
            ShapeAllocation s = shape_alloc(m, tile_count_for(m, sk == 1), p.persistent);
            if (s.peak > p.peak) p.peak = s.peak;
            p.shape_peak = std::max(p.shape_peak, s.peak);
        }
    p.slack = p.peak < kMemLimitBytes ? kMemLimitBytes - p.peak : 0;
    return p;
}

struct Batch {
    u32 tile_begin, tile_count, rows;
};
struct Routing {
    unsigned tiles = 0, batches = 0;
    std::array<Batch, 32> batch{};
    std::array<u32, kE + 1> offsets{};
    std::array<u32, kE> counts{};
};
Routing build_routing(unsigned m, bool skewed) {
    Routing rt;
    for (unsigned r = 0; r < m; ++r)
        for (unsigned j = 0; j < 6; ++j) ++rt.counts[slot_expert(r, j, skewed)];
    for (unsigned e = 0; e < kE; ++e) rt.offsets[e + 1] = rt.offsets[e] + rt.counts[e];
    for (unsigned e = 0; e < kE; ++e) rt.tiles += (rt.counts[e] + 63) / 64;
    // Partition contiguous tiles into <= kOutRows row batches.
    unsigned tile_index = 0, sb = 0, bcnt = 0, brt = 0;
    for (unsigned e = 0; e < kE; ++e) {
        unsigned c = rt.counts[e];
        for (unsigned off = 0; off < c; off += 64) {
            unsigned rr = std::min(64u, c - off);
            if (brt && brt + rr > kOutRows) {
                rt.batch[rt.batches++] = {sb, bcnt, brt};
                sb = tile_index;
                bcnt = 0;
                brt = 0;
            }
            if (bcnt == 0) sb = tile_index;
            ++bcnt;
            brt += rr;
            ++tile_index;
        }
    }
    if (bcnt) rt.batch[rt.batches++] = {sb, bcnt, brt};
    return rt;
}

struct ShapeDev {
    DevBuf<u16> out;
    DevBuf<u16> mid;
    DevBuf<float> mid_scale;
    DevBuf<u32> jobs;
    DevBuf<ExpertTile> tiles;
    DevBuf<u32> count;
    BenchParams bp{};
    Routing rt;
    unsigned rows = 0;
    ShapeDev() = default;
    ShapeDev(ShapeDev &&) noexcept = default;
    ShapeDev &operator=(ShapeDev &&) noexcept = default;
    ShapeDev(const ShapeDev &) = delete;
    ShapeDev &operator=(const ShapeDev &) = delete;
};

ShapeDev alloc_shape(MemTracker &tr, unsigned m, bool skewed, uint64_t seed,
                     const DevBuf<hm_expert_u2> &table) {
    ShapeDev d;
    d.rows = 6u * m;
    d.rt = build_routing(m, skewed);
    d.out = DevBuf<u16>(tr, size_t(kOutRows) * kK, "out");
    d.mid = DevBuf<u16>(tr, size_t(d.rows) * kH, "mid");
    d.mid_scale = DevBuf<float>(tr, size_t(d.rows) * kBlocks, "mid_scale");
    d.jobs = DevBuf<u32>(tr, d.rows, "jobs");
    d.tiles = DevBuf<ExpertTile>(tr, d.rt.tiles, "tiles");
    d.count = DevBuf<u32>(tr, 1, "count");

    // Upload tiles + batch-local job slots.
    HostBuf<ExpertTile> h_tiles(tr, d.rt.tiles, "host_tiles");
    HostBuf<u32> h_jobs(tr, d.rows, "host_jobs");
    {
        unsigned ti = 0;
        for (unsigned e = 0; e < kE; ++e)
            for (unsigned off = 0; off < d.rt.counts[e]; off += 64)
                h_tiles.p[ti++] = {e, d.rt.offsets[e] + off,
                                   std::min(64u, d.rt.counts[e] - off)};
    }
    for (unsigned b = 0; b < d.rt.batches; ++b) {
        const Batch &bt = d.rt.batch[b];
        unsigned pos0 = h_tiles.p[bt.tile_begin].begin;
        unsigned stride = 17;
        while (std::__gcd(stride, bt.rows) != 1) stride += 2;
        unsigned shift = (b * 7919u) % bt.rows;
        for (unsigned i = 0; i < bt.rows; ++i)
            h_jobs.p[pos0 + i] = (i * stride + shift) % bt.rows;
    }
    check(hipMemcpy(d.tiles.p, h_tiles.p, size_t(d.rt.tiles) * sizeof(ExpertTile),
                    hipMemcpyHostToDevice));
    check(hipMemcpy(d.jobs.p, h_jobs.p, size_t(d.rows) * 4, hipMemcpyHostToDevice));
    u32 tcount = d.rt.tiles;
    check(hipMemcpy(d.count.p, &tcount, sizeof(u32), hipMemcpyHostToDevice));

    // Chunked mid + mid_scale generation/upload.
    const unsigned chunk_rows = 64;
    HostBuf<u16> h_mid(tr, size_t(chunk_rows) * kH, "host_mid_chunk");
    HostBuf<float> h_sc(tr, size_t(chunk_rows) * kBlocks, "host_scale_chunk");
    Rng rng(seed + (skewed ? 0x1000ull : 0ull));
    for (unsigned r0 = 0; r0 < d.rows; r0 += chunk_rows) {
        unsigned nr = std::min(chunk_rows, d.rows - r0);
        for (unsigned r = 0; r < nr; ++r) {
            for (unsigned b = 0; b < kBlocks; ++b) {
                float peak = 0.25f + 1.75f * rng.unit();
                float sc = activation_scale(fmaxf(peak, 1.e-4f));
                float inv = inverse_activation_scale(sc);
                size_t base = (size_t(r) * kBlocks + b) * 32;
                for (unsigned j = 0; j < 32; ++j)
                    h_mid.p[base + j] =
                        round_e4m3((2.0f * rng.unit() - 1.0f) * peak * inv);
                h_sc.p[size_t(r) * kBlocks + b] = mx_group_scale(sc);
            }
        }
        check(hipMemcpy(d.mid.p + size_t(r0) * kH, h_mid.p, size_t(nr) * kH * 2,
                        hipMemcpyHostToDevice));
        check(hipMemcpy(d.mid_scale.p + size_t(r0) * kBlocks, h_sc.p,
                        size_t(nr) * kBlocks * 4, hipMemcpyHostToDevice));
    }
    d.bp.k = kK;
    d.bp.hidden = kH;
    d.bp.out = reinterpret_cast<hm_bf16 *>(d.out.p);
    d.bp.mid = d.mid.p;
    d.bp.mid_scale = d.mid_scale.p;
    d.bp.jobs = d.jobs.p;
    d.bp.tiles = d.tiles.p;
    d.bp.count = d.count.p;
    d.bp.routed = table.p;
    return d;
}

void launch_kernel(bool cut, const BenchParams &bp, dim3 grid, u32 *err) {
    if (cut)
        w2_kernel<true><<<grid, 256, 0, 0>>>(bp, err);
    else
        w2_kernel<false><<<grid, 256, 0, 0>>>(bp, err);
    check(hipGetLastError());
}
void launch_shape(bool cut, const ShapeDev &d, u32 *err) {
    const dim3 grid((kK + 63) / 64, 1);
    for (unsigned b = 0; b < d.rt.batches; ++b) {
        BenchParams bp = d.bp;
        bp.tiles = d.tiles.p + d.rt.batch[b].tile_begin;
        bp.count = d.count.p;
        launch_kernel(cut, bp, dim3(grid.x, d.rt.batch[b].tile_count, 1), err);
    }
}

size_t count_sentinel(const u16 *v, size_t n, u16 s) {
    size_t k = 0;
    for (size_t i = 0; i < n; ++i)
        if (v[i] == s) ++k;
    return k;
}
struct ParityReport {
    size_t bytes_compared = 0, poison_a = 0, poison_b = 0, batches = 0;
};
ParityReport check_parity(MemTracker &tr, const ShapeDev &d, DevBuf<u32> &d_err) {
    HostBuf<u16> outA(tr, size_t(kOutRows) * kK, "outA");
    HostBuf<u16> chunkB(tr, size_t(kCompareRows) * kK, "chunkB");
    ParityReport rep;
    rep.batches = d.rt.batches;
    for (unsigned b = 0; b < d.rt.batches; ++b) {
        const Batch &bt = d.rt.batch[b];
        size_t elems = size_t(bt.rows) * kK;
        size_t bytes = elems * 2;
        // Arm A: 0xA5 poison; copy full batch to host outA.
        check(hipMemsetAsync(d.out.p, 0xA5, bytes, 0));
        {
            BenchParams bp = d.bp;
            bp.tiles = d.tiles.p + bt.tile_begin;
            launch_kernel(false, bp, dim3((kK + 63) / 64, bt.tile_count, 1), d_err.p);
        }
        check(hipStreamSynchronize(0));
        check(hipMemcpy(outA.p, d.out.p, bytes, hipMemcpyDeviceToHost));
        rep.poison_a += count_sentinel(outA.p, elems, 0xa5a5u);
        // Arm B: 0x5A poison; chunked device->host compare.
        check(hipMemsetAsync(d.out.p, 0x5A, bytes, 0));
        {
            BenchParams bp = d.bp;
            bp.tiles = d.tiles.p + bt.tile_begin;
            launch_kernel(true, bp, dim3((kK + 63) / 64, bt.tile_count, 1), d_err.p);
        }
        check(hipStreamSynchronize(0));
        for (unsigned r0 = 0; r0 < bt.rows; r0 += kCompareRows) {
            unsigned nr = std::min(kCompareRows, bt.rows - r0);
            size_t off = size_t(r0) * kK;
            size_t n = size_t(nr) * kK;
            check(hipMemcpy(chunkB.p, d.out.p + off, n * 2, hipMemcpyDeviceToHost));
            if (std::memcmp(outA.p + off, chunkB.p, n * 2) != 0)
                fail("0-ULP parity mismatch between Arm A and Arm B");
            rep.poison_b += count_sentinel(chunkB.p, n, 0x5a5au);
        }
        rep.bytes_compared += bytes;
    }
    if (rep.poison_a != 0) fail("0xA5 sentinel survived Arm A output");
    if (rep.poison_b != 0) fail("0x5A sentinel survived Arm B output");
    return rep;
}

struct TimingStats {
    float median_ms = 0, min_ms = 0, max_ms = 0;
    std::vector<float> samples; // chronological raw samples
};
TimingStats summarize(const std::vector<float> &raw) {
    TimingStats st;
    st.samples = raw;
    std::vector<float> v = raw;
    std::sort(v.begin(), v.end());
    st.min_ms = v.front();
    st.max_ms = v.back();
    size_t n = v.size();
    st.median_ms = (n % 2) ? v[n / 2] : 0.5f * (v[n / 2 - 1] + v[n / 2]);
    return st;
}

} // namespace w2bench

int main(int argc, char **argv) {
    using namespace w2bench;
    unsigned reps = 10, warmup = 2, flush_mb = 64, arena_experts = 20;
    bool seen_reps = false, seen_warmup = false, seen_flush = false, seen_arena = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--help") {
            usage(stdout);
            return 0;
        } else if (a == "--reps") {
            if (seen_reps || i + 1 >= argc) fail("invalid or duplicate --reps");
            if (!parse_u32_strict(argv[++i], 1, 1000, reps)) fail("invalid --reps");
            seen_reps = true;
        } else if (a == "--warmup") {
            if (seen_warmup || i + 1 >= argc) fail("invalid or duplicate --warmup");
            if (!parse_u32_strict(argv[++i], 0, 100, warmup)) fail("invalid --warmup");
            seen_warmup = true;
        } else if (a == "--flush-mb") {
            if (seen_flush || i + 1 >= argc) fail("invalid or duplicate --flush-mb");
            if (!parse_u32_strict(argv[++i], 1, 1024, flush_mb)) fail("invalid --flush-mb");
            seen_flush = true;
        } else if (a == "--arena-experts") {
            if (seen_arena || i + 1 >= argc) fail("invalid or duplicate --arena-experts");
            if (!parse_u32_strict(argv[++i], 1, kE, arena_experts))
                fail("invalid --arena-experts");
            seen_arena = true;
        } else {
            usage(stderr);
            fail("unknown CLI argument");
        }
    }

    // Exact worst-case pre-check before any allocation.
    MemPlan plan = compute_plan(arena_experts, flush_mb);
    if (!(plan.peak < kMemLimitBytes)) {
        std::fprintf(stderr, "pre-check plan= %zu B (limit %zu B)\n", plan.peak,
                     kMemLimitBytes);
        fail("MemTracker pre-check failed");
    }

    hipDeviceProp_t prop{};
    check(hipGetDeviceProperties(&prop, 0));
    std::string arch(prop.gcnArchName);
    if (arch.rfind("gfx1151", 0) != 0) fail("device does not match gfx1151");
    check(hipSetDevice(0));

    hipFuncAttributes attr_a{}, attr_b{};
    check(hipFuncGetAttributes(&attr_a, reinterpret_cast<const void *>(&w2_kernel<false>)));
    check(hipFuncGetAttributes(&attr_b, reinterpret_cast<const void *>(&w2_kernel<true>)));
    if (!(attr_a.sharedSizeBytes >= 35072 && attr_a.sharedSizeBytes <= 35584 &&
          attr_a.sharedSizeBytes > 32768))
        fail("Arm A static LDS is not 35,072 B");
    if (!(attr_b.sharedSizeBytes >= 26112 && attr_b.sharedSizeBytes <= 26624 &&
          attr_b.sharedSizeBytes <= 32768))
        fail("Arm B static LDS exceeds 26,112/+512 B");
    if (attr_a.localSizeBytes != 0 || attr_b.localSizeBytes != 0)
        fail("unexpected private scratch / spills");
    if (attr_a.maxThreadsPerBlock < 256 || attr_b.maxThreadsPerBlock < 256)
        fail("unexpected maxThreadsPerBlock");

    hipEvent_t ev_begin, ev_end;
    check(hipEventCreate(&ev_begin));
    check(hipEventCreate(&ev_end));

    const unsigned m_list[3] = {1024, 2048, 4096};
    MemTracker tracker;
    std::printf(
        "{\"bench\":\"w2_bm64_v2_bench\",\"target\":\"%s\",\"reps\":%u,\"warmup\":%u,"
        "\"flush_mb\":%u,\"arena_experts\":%u,\"mem_limit_mib\":240,"
        "\"plan_peak_bytes\":%zu,\"plan_slack_bytes\":%zu,"
        "\"shared_stock\":%zu,\"shared_cut\":%zu,\"regs_stock\":%d,\"regs_cut\":%d,"
        "\"private_stock\":%zu,\"private_cut\":%zu,\"device\":\"%s\"}\n",
        arch.c_str(), reps, warmup, flush_mb, arena_experts, plan.peak, plan.slack,
        attr_a.sharedSizeBytes, attr_b.sharedSizeBytes, attr_a.numRegs, attr_b.numRegs,
        attr_a.localSizeBytes, attr_b.localSizeBytes, prop.name);

    {
        // Persistent owner buffers; all destruct before the leak check below.
        const size_t arena_bytes = size_t(arena_experts) * kExpertStride;
        DevBuf<u8> arena(tracker, arena_bytes, "weights_arena");
        {
            HostBuf<u8> chunk(tracker, kArenaFillChunk, "arena_fill_chunk");
            Rng rng(0xa5a5a5a5ull);
            for (size_t off = 0; off < arena_bytes; off += kArenaFillChunk) {
                size_t n = std::min(kArenaFillChunk, arena_bytes - off);
                for (size_t i = 0; i < n; ++i) chunk.p[i] = u8(rng.u32v());
                check(hipMemcpy(arena.p + off, chunk.p, n, hipMemcpyHostToDevice));
            }
        }
        DevBuf<hm_expert_u2> table(tracker, kE, "expert_table");
        {
            HostBuf<hm_expert_u2> th(tracker, kE, "host_table");
            for (unsigned e = 0; e < kE; ++e) {
                size_t slot = e % arena_experts;
                u8 *base = arena.p + slot * kExpertStride;
                const u8 *wd = base;
                const u32 *codes = reinterpret_cast<const u32 *>(base + kMatrixDataBytes);
                hm_scales2 sc{codes, kLut, nullptr, nullptr, nullptr};
                hm_weights_u2 wm{wd, sc};
                th.p[e].w1 = wm;
                th.p[e].w3 = wm;
                th.p[e].w2 = wm;
            }
            check(hipMemcpy(table.p, th.p, sizeof(hm_expert_u2) * kE, hipMemcpyHostToDevice));
        }
        const size_t flush_bytes = size_t(flush_mb) << 20;
        DevBuf<uint4> flush_buf(tracker, flush_bytes / 16, "flush");
        check(hipMemset(flush_buf.p, 0x5a, flush_bytes));
        DevBuf<unsigned> flush_sink(tracker, 256, "flush_sink");
        DevBuf<u32> d_err(tracker, 1, "device_error");
        const unsigned flush_blocks = 80;
        const unsigned n_vec = unsigned(flush_bytes / 16);

        // Phase 1: full 0-ULP parity (A=0xA5 vs B=0x5A) per shape.
        for (unsigned m : m_list)
            for (int sk = 0; sk < 2; ++sk) {
                bool skewed = sk == 1;
                const char *rn = skewed ? "skewed" : "balanced";
                ShapeDev d = alloc_shape(tracker, m, skewed, 0xc4b0000ull + m, table);
                check(hipMemsetAsync(d_err.p, 0, sizeof(u32), 0));
                ParityReport rep = check_parity(tracker, d, d_err);
                u32 errv = 0;
                check(hipMemcpy(&errv, d_err.p, sizeof(u32), hipMemcpyDeviceToHost));
                if (errv != 0) fail("device error during parity");
                std::printf(
                    "{\"parity\":\"ok\",\"routing\":\"%s\",\"M\":%u,\"K\":%u,\"N\":%u,"
                    "\"E\":%u,\"tiles\":%u,\"batches\":%zu,\"bytes_compared\":%zu,"
                    "\"poison_a\":%zu,\"poison_b\":%zu,\"poison_bytes\":\"0xA5_vs_0x5A\"}\n",
                    rn, m, kH, kK, kE, d.rt.tiles, rep.batches, rep.bytes_compared,
                    rep.poison_a, rep.poison_b);
            }
        std::puts("{\"parity_phase\":\"complete\"}");

        // Phase 2: interleaved AB/BA timing, one d_err reset per shape.
        for (unsigned m : m_list)
            for (int sk = 0; sk < 2; ++sk) {
                bool skewed = sk == 1;
                const char *rn = skewed ? "skewed" : "balanced";
                ShapeDev d = alloc_shape(tracker, m, skewed, 0xc4b0000ull + m, table);
                check(hipMemsetAsync(d_err.p, 0, sizeof(u32), 0));
                auto timed_run = [&](bool cut) -> float {
                    flush_kernel<<<flush_blocks, 256, 0, 0>>>(flush_buf.p, flush_sink.p,
                                                               n_vec);
                    check(hipGetLastError());
                    check(hipEventRecord(ev_begin, 0));
                    launch_shape(cut, d, d_err.p);
                    check(hipEventRecord(ev_end, 0));
                    check(hipEventSynchronize(ev_end));
                    float ms = 0.f;
                    check(hipEventElapsedTime(&ms, ev_begin, ev_end));
                    if (!(ms > 0.f && std::isfinite(ms))) fail("invalid HIP elapsed time");
                    return ms;
                };
                for (unsigned i = 0; i < warmup; ++i) {
                    (void)timed_run(false);
                    (void)timed_run(true);
                }
                std::vector<float> sa, sb;
                sa.reserve(reps);
                sb.reserve(reps);
                for (unsigned r = 0; r < reps; ++r) {
                    if (r % 2 == 0) {
                        sa.push_back(timed_run(false));
                        sb.push_back(timed_run(true));
                    } else {
                        sb.push_back(timed_run(true));
                        sa.push_back(timed_run(false));
                    }
                }
                u32 errv = 0;
                check(hipMemcpy(&errv, d_err.p, sizeof(u32), hipMemcpyDeviceToHost));
                if (errv != 0) fail("sticky device error after timing");
                const double flops = 12.0 * double(m) * kK * kH;
                auto emit = [&](const char *name, const std::vector<float> &raw) {
                    TimingStats st = summarize(raw);
                    std::printf(
                        "{\"kernel\":\"%s\",\"routing\":\"%s\",\"M\":%u,\"K\":%u,\"N\":%u,"
                        "\"E\":%u,\"tiles\":%u,\"batches\":%u,\"useful_GFLOP\":%.6f,"
                        "\"median_ms\":%.7g,\"min_ms\":%.7g,\"max_ms\":%.7g,\"TFLOPS\":%.6f,"
                        "\"samples_ms\":[",
                        name, rn, m, kH, kK, kE, d.rt.tiles, d.rt.batches, flops / 1e9,
                        st.median_ms, st.min_ms, st.max_ms,
                        flops / (double(st.median_ms) * 1e9));
                    for (size_t i = 0; i < st.samples.size(); ++i)
                        std::printf("%s%.7g", i ? "," : "", st.samples[i]);
                    std::puts("]}");
                };
                emit("armA_stock", sa);
                emit("armB_cut", sb);
            }
        check(hipEventDestroy(ev_begin));
        check(hipEventDestroy(ev_end));
    } // all DevBuf/HostBuf destructors run here
    if (tracker.peak > plan.peak) fail("pre-check under-estimated live peak");
    if (tracker.current != 0) fail("memory leak detected");
    std::printf(
        "{\"mem_peak_bytes\":%zu,\"mem_peak_mib\":%.3f,\"mem_allocations\":%zu,"
        "\"mem_current_bytes\":%zu,\"plan_peak_bytes\":%zu}\n",
        tracker.peak, double(tracker.peak) / (1024.0 * 1024.0), tracker.allocations,
        tracker.current, plan.peak);
    std::puts("{\"correct\":true}");
    return 0;
}
