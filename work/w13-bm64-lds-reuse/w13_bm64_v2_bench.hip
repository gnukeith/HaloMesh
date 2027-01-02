// Standalone gfx1151 microbenchmark for Routed U2 W13 BM64
// (grouped_project<First=true, Shared=false, Rows=64, Panel::padded>).
//
//   Arm A: verbatim stock schedule, 52,608 B static LDS -> 2 CTAs/WGP.
//   Arm B: LDS stage reuse, 35,072 B static LDS -> 3 CTAs/WGP (+50% waves).
//          W1 and W3 serialize over one shared depth-4 weight panel behind
//          barriers that retire every read before the next write.
//
// Build on a dev machine (never compile on cluster compute nodes):
//   hipcc --offload-arch=gfx1151 -std=c++20 -O3 w13_bm64_v2_bench.hip \
//         -o w13_bm64_v2_bench
// Run:
//   ./w13_bm64_v2_bench --reps 10 --warmup 2 --flush-mb 64
//
// Shape matrix: M in {1024, 2048, 4096}, K=5120, H=768, E=384, balanced and
// skewed routing. Outputs are 0xA5 poisoned; a MemTracker pre-check enforces
// < 240 MiB total device memory before any allocation; full 0-ULP bit-exact
// parity (including raw write coverage) runs for every shape before any
// interleaved AB/BA timing.
//
// Memory note: full-model routed W13 weights for E=384, H=768, K=5120 are
// 384 * 2 * (768*5120/2) = 1.51 GB and the real grouped scratch reserves
// 6*M*K*2 = 240 MiB for `out` alone at M=4096. To honor the mandated
// < 240 MiB MemTracker guard this standalone harness:
//   1. uses a compact scratch view (out[m,k] + two scale planes, mid[6m,H],
//      mid_scale[6m,H/32]). The compared kernel reads out[src<K...] with
//      src = jobs/6 < m, so its access pattern is unchanged;
//   2. aliases all 384 expert descriptors onto a 20-expert (~80 MB) weight
//      arena (3,993,600 B per expert, 24x the 32 MiB MALL), so every tile
//      still streams from DRAM with no reuse across tiles.
// The LDS layout, staging, barriers, depth-4 prefetch and compute of both
// arms are verbatim from kernels/hip/linear.hip's W13 BM64 U2 specialization
// (dead Rows/Layout/Shared-only branches omitted).
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace w13bench {

using u8 = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using hm_bf16 = uint16_t;

// ---------------------------------------------------------------------------
// Minimal POD mirrors of halomesh_kernels.h / grouped.hpp
// ---------------------------------------------------------------------------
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
    u32 m, k, hidden, experts;
    hm_bf16 *out;       // [m*k] values then two float scale planes (m*blocks each)
    hm_bf16 *mid;       // [6*m*hidden]
    float *mid_scale;   // [6*m*(hidden/32)]
    const u32 *jobs;    // [6*m]
    const float *routes; // [6*m]
    const ExpertTile *tiles;
    const u32 *count;
    const hm_expert_u2 *routed; // [experts]
};
struct BenchScratchView {
    hm_bf16 *out, *mid;
    float *mid_scale;
    const u32 *jobs;
    const float *routes;
    const ExpertTile *tiles;
    const u32 *count;
};
__device__ __forceinline__ BenchScratchView bench_scratch(const BenchParams &p) {
    return {p.out, p.mid, p.mid_scale, p.jobs, p.routes, p.tiles, p.count};
}

// ---------------------------------------------------------------------------
// formats.hpp / packed.hpp / common.hpp mirrors
// ---------------------------------------------------------------------------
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
__device__ __forceinline__ float swiglu(float gate, float up) {
    gate = fminf(gate, 10.0f);
    up = fmaxf(-10.0f, fminf(10.0f, up));
    return (gate / (1.0f + expf(-gate))) * up;
}
__device__ __forceinline__ float projected_swiglu(float gate, float up) {
    return swiglu(expand_bf(bf16(gate)), expand_bf(bf16(up)));
}
__device__ __forceinline__ void reject_dev(unsigned *err, unsigned code = 3u) {
    atomicCAS(err, 0u, code);
}
__device__ __forceinline__ float finish_hidden(float gate, float up, float route,
                                                unsigned *err) {
    if (!isfinite(expand_bf(bf16(gate))) || !isfinite(expand_bf(bf16(up)))) reject_dev(err);
    return expand_bf(bf16(projected_swiglu(gate, up) * route));
}
template <class T> __device__ __forceinline__ T load(const void *p) {
    T v;
    __builtin_memcpy(&v, __builtin_assume_aligned(p, alignof(T)), sizeof(v));
    return v;
}
__device__ __forceinline__ void sync_lds() { __work_group_barrier(__CLK_LOCAL_MEM_FENCE); }

// packed.hpp U2 scale decode.
__host__ __device__ __forceinline__ u8 patch8(u8 value, unsigned bit, hm_exceptions e,
                                               const u8 *values) {
    if (!(e.mask & bit)) return value;
    size_t pos = size_t(e.base) + __builtin_popcount(e.mask & (bit - 1));
    return values[pos];
}
__host__ __device__ __forceinline__ u8 unpack_scale2(hm_scales2 s, size_t i, unsigned word) {
    unsigned code = word >> (2 * (i % 16)) & 3;
    u8 raw = u8(s.lut >> (code * 8));
    return s.pages ? patch8(raw, 1u << (i % 32),
                            s.exceptions[s.pages[i / 1024] + i / 32 % 32], s.values)
                   : raw;
}

// formats.hpp strip_row + common.hpp BfTile + linear.hip Tile.
__host__ __device__ __forceinline__ unsigned strip_row(unsigned row, unsigned strip) {
    return row ^ (2 * strip);
}
using Strip = unsigned short __attribute__((ext_vector_type(8)));
using Eight = Strip;
using BfFragment = short __attribute__((ext_vector_type(16)));
using Fragment = BfFragment;
using Acc = float __attribute__((ext_vector_type(8)));
template <unsigned Rows> struct BfTile {
    static_assert(Rows % 8 == 0);
    struct Halves {
        Strip lo, hi;
    };
    Strip strip[4][Rows];
    __device__ void put_strip(unsigned r, unsigned j, Strip v) { strip[j][strip_row(r, j)] = v; }
    __device__ void put(unsigned r, unsigned half, BfFragment f) {
        auto v = __builtin_bit_cast(Halves, f);
        put_strip(r, 2 * half, v.lo);
        put_strip(r, 2 * half + 1, v.hi);
    }
    __device__ BfFragment get(unsigned r, unsigned half) const {
        unsigned j = 2 * half;
        Halves v{strip[j][strip_row(r, j)], strip[j + 1][strip_row(r, j + 1)]};
        return __builtin_bit_cast(BfFragment, v);
    }
};
template <unsigned Rows, unsigned Lanes = 4> struct Tile {
    static constexpr unsigned lanes = Lanes;
    __device__ static unsigned scale_row(unsigned c, unsigned) { return c; }
    BfTile<Rows> data;
    float scale[Rows];
    unsigned padding[32 / Lanes];
};
struct ActTile {
    BfTile<64> data;
    float scale[2][32];
    unsigned padding[8];
};
static_assert(sizeof(BfTile<64>) == 4096);
static_assert(sizeof(Tile<64>) == 4384);
static_assert(sizeof(ActTile) == 4384);

// WeightPanel<false, 4>, WeightLoad, fetch_weight / decode_weight<false,true> /
// stage_weight<false, true> for routed U2 (non-eight-bit, IntegerDot=true).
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
__device__ __forceinline__ void stage_weight(Tile<64> *panel, unsigned c, WeightLoad v,
                                             unsigned *err) {
    WeightPanel<4> pos(threadIdx.x);
    unsigned slot = pos.block;
    auto &tile = panel[slot];
    if (v.code == 255) reject_dev(err);
    tile.scale[Tile<64>::scale_row(c, slot)] = scale_u8(u8(v.code));
    tile.data.put(c, 0, decode_weight_fp4_int(uint2{v.data.x, v.data.y}));
    tile.data.put(c, 1, decode_weight_fp4_int(uint2{v.data.z, v.data.w}));
}

// wave.hpp exchange / maximum<Width> (used by the W13 epilogue).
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
template <unsigned Width> __device__ __forceinline__ float maximum(float v) {
    static_assert(Width == 4 || Width == 8 || Width == 16 || Width == 32);
    if constexpr (Width == 32) v = fmaxf(v, exchange<16>(v));
    if constexpr (Width >= 16) v = fmaxf(v, exchange<8>(v));
    if constexpr (Width >= 8) v = fmaxf(v, exchange<4>(v));
    if constexpr (Width == 4) asm("v_max_f32_e32 %0, %1, %1" : "=v"(v) : "v"(v));
    asm("v_max_f32_dpp %0, %1, %1 quad_perm:[2,3,0,1]" : "=v"(v) : "v"(v));
    asm("v_max_f32_dpp %0, %1, %1 quad_perm:[1,0,3,2]" : "=v"(v) : "v"(v));
    return v;
}

// linear.hip grouped_dot / grouped_columns2 (K32 rounding + scale order).
template <bool Shared, class W>
__device__ __forceinline__ void grouped_columns2(Acc &r0, Acc &r1, Fragment lo, Fragment hi,
                                                 const Acc &sx, const W &w, unsigned c0,
                                                 unsigned c1, unsigned slot) {
    Acc p0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(lo, w.data.get(c0, 0), Acc{});
    p0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(hi, w.data.get(c0, 1), p0);
    Acc p1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(lo, w.data.get(c1, 0), Acc{});
    p1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(hi, w.data.get(c1, 1), p1);
    float sw0 = w.scale[W::scale_row(c0, slot)];
    float sw1 = w.scale[W::scale_row(c1, slot)];
    if constexpr (!Shared) {
#pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
            p0[i] = __builtin_rintf(p0[i]);
            p1[i] = __builtin_rintf(p1[i]);
        }
    }
    Acc s0, s1;
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
        s0[i] = p0[i] * sx[i];
        s1[i] = p1[i] * sx[i];
    }
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
        r0[i] = fmaf(s0[i], sw0, r0[i]);
        r1[i] = fmaf(s1[i], sw1, r1[i]);
    }
}

// ---------------------------------------------------------------------------
// W13 BM64 U2 kernel specialization.
//   Phased == false: verbatim stock schedule (a[4] + weights[2][4] = 52,608 B).
//   Phased == true : LDS stage reuse (a[4] + weights[1][4] = 35,072 B).
// ---------------------------------------------------------------------------
template <bool Phased>
__global__ __launch_bounds__(256) void w13_bm64_kernel(BenchParams p, unsigned *err) {
    BenchScratchView s = bench_scratch(p);
    const u32 count = *s.count;
    if (!count) return;
    if (blockIdx.y >= count) return;
    const ExpertTile tile = s.tiles[blockIdx.y];
    const hm_expert_u2 &w = p.routed[tile.id];
    const unsigned t = threadIdx.x;
    const unsigned start = 64u * blockIdx.x;
    const unsigned lane = t % 16, half = t / 16 % 2, wave = t / 32;
    const unsigned row = t / 4, strip = t % 4;
    const unsigned base = (wave / 2) * 16;
    const unsigned bc = (wave % 2) * 32;
    const unsigned col = start + bc;
    const unsigned n = p.hidden;
    const unsigned blocks = p.k / 32;
    const hm_bf16 *input = s.out;
    const float *scales = reinterpret_cast<const float *>(s.out + size_t(p.m) * p.k);
    size_t src = tile.begin + row;
    if (row < tile.rows) src = p.jobs[src] / 6;
    constexpr unsigned projections = 2, loaders = 4, depth = 4, workers = 256, loads = 1;
    const unsigned weight_row = t / loaders;
    using A = ActTile;
    using W = Tile<64>;
    constexpr bool phased_weights = Phased;
    constexpr unsigned planes = phased_weights ? 1u : projections;
    __shared__ A a[depth];
    __shared__ W weights[planes][depth];
    Acc result[projections][2]{};
    WeightLoad next_w[projections][loads];
    auto fetch_plane = [&](unsigned q, unsigned z) {
        auto matrix = q ? w.w3 : w.w1;
#pragma unroll
        for (unsigned i = 0; i < loads; ++i)
            next_w[q][i] = fetch_weight(matrix, start + weight_row + i * (workers / loaders), n,
                                        blocks, z);
    };
    auto fetch_panel = [&](unsigned z) {
#pragma unroll
        for (unsigned q = 0; q < projections; ++q) fetch_plane(q, z);
    };
    auto stage_plane = [&](unsigned q, unsigned plane, unsigned z) {
#pragma unroll
        for (unsigned i = 0; i < loads; ++i) {
            unsigned c = weight_row + i * (workers / loaders);
            auto v = next_w[q][i];
            unsigned b = z + WeightPanel<4>(t).block;
            size_t index = size_t(start + c) * blocks + b;
            if (start + c < n && b < blocks)
                v.code = unpack_scale2(q ? w.w3.scales : w.w1.scales, index, v.code);
            stage_weight(weights[plane], c, v, err);
        }
        __builtin_amdgcn_sched_barrier(0);
    };
    auto stage_activations = [&](const Eight *next_x, const float *next_scale) {
        if (row < 64) {
#pragma unroll
            for (unsigned b = 0; b < depth; ++b) {
                a[b].data.put_strip(row, strip, next_x[b]);
                if (!strip) a[b].scale[row & 1][row >> 1] = next_scale[b];
            }
        }
    };
    fetch_panel(0);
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
        if constexpr (phased_weights) {
            auto phase = [&]<unsigned Q>() {
                stage_plane(Q, 0, z);
                if constexpr (!Q) stage_activations(next_x, next_scale);
                sync_lds();
                if (z + depth < blocks) fetch_plane(Q, z + depth);
                if (base < tile.rows && col < n) {
#pragma unroll
                    for (unsigned b = 0; b < depth; ++b) {
                        if (z + b >= blocks) break;
                        auto lo = a[b].data.get(base + lane, 0);
                        auto hi = a[b].data.get(base + lane, 1);
                        const float *sp = &a[b].scale[half][base >> 1];
                        float4 s_lo = load<float4>(sp), s_hi = load<float4>(sp + 4);
                        Acc sx{s_lo.x, s_lo.y, s_lo.z, s_lo.w, s_hi.x, s_hi.y, s_hi.z, s_hi.w};
                        grouped_columns2<false>(result[Q][0], result[Q][1], lo, hi, sx,
                                                weights[0][b], bc + lane, bc + 16 + lane, b);
                    }
                }
            };
            phase.template operator()<0>();
            sync_lds(); // retire every W1 read before W3 reuses the panel
            phase.template operator()<1>();
        } else {
#pragma unroll
            for (unsigned q = 0; q < projections; ++q) stage_plane(q, q, z);
            stage_activations(next_x, next_scale);
            sync_lds();
            if (z + depth < blocks) fetch_panel(z + depth);
            if (base >= tile.rows || col >= n) continue;
#pragma unroll
            for (unsigned b = 0; b < depth; ++b) {
                if (z + b >= blocks) break;
                auto lo = a[b].data.get(base + lane, 0);
                auto hi = a[b].data.get(base + lane, 1);
                const float *sp = &a[b].scale[half][base >> 1];
                float4 s_lo = load<float4>(sp), s_hi = load<float4>(sp + 4);
                Acc sx{s_lo.x, s_lo.y, s_lo.z, s_lo.w, s_hi.x, s_hi.y, s_hi.z, s_hi.w};
#pragma unroll
                for (unsigned q = 0; q < projections; ++q)
                    grouped_columns2<false>(result[q][0], result[q][1], lo, hi, sx,
                                            weights[q][b], bc + lane, bc + 16 + lane, b);
            }
        }
    }
    if (col >= n) return;
#pragma unroll
    for (unsigned d = 0; d < 8; ++d) {
        unsigned r = base + 2 * d + half;
        __builtin_amdgcn_sched_barrier(0);
        if (r >= tile.rows) continue;
        unsigned pos = tile.begin + r;
        float route = p.routes[p.jobs[pos]];
        float lo = finish_hidden(result[0][0][d], result[1][0][d], route, err);
        float hi = finish_hidden(result[0][1][d], result[1][1][d], route, err);
        if (!isfinite(lo) || !isfinite(hi)) reject_dev(err);
        float peak = maximum<16>(fmaxf(fabsf(lo), fabsf(hi)));
        float sc = activation_scale(fmaxf(peak, 1.e-4f));
        size_t i = size_t(pos) * p.hidden + col;
        if (!lane) s.mid_scale[i / 32] = mx_group_scale(sc);
        s.mid[i + lane] = round_e4m3(lo * inverse_activation_scale(sc));
        s.mid[i + lane + 16] = round_e4m3(hi * inverse_activation_scale(sc));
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

// ---------------------------------------------------------------------------
// Host harness
// ---------------------------------------------------------------------------
constexpr unsigned kK = 5120, kH = 768, kE = 384;
constexpr unsigned kBlocks = kK / 32; // 160
constexpr u32 kLut = 0x79787776u;     // finite scale bytes 0x76..0x79
constexpr size_t kMatrixDataBytes = size_t(kH) * kBlocks * 16; // 1,966,080
constexpr size_t kMatrixCodeWords = (size_t(kH) * kBlocks + 15) / 16; // 7,680
constexpr size_t kMatrixCodeBytes = kMatrixCodeWords * 4; // 30,720
constexpr size_t kExpertStride = 2 * (kMatrixDataBytes + kMatrixCodeBytes); // 3,993,600
constexpr size_t kMemLimitBytes = 240ull << 20;

static void fail(const char *msg) {
    std::printf("{\"error\":\"%s\",\"correct\":false}\n", msg);
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
}
static void check(hipError_t st) {
    if (st != hipSuccess) fail(hipGetErrorString(st));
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

// Tracks every device allocation and enforces the < 240 MiB pre-check.
struct MemTracker {
    size_t current = 0, peak = 0, allocations = 0;
    void *alloc(size_t bytes, const char *what) {
        if (bytes == 0) fail("zero-size allocation");
        if (current + bytes >= kMemLimitBytes) {
            std::fprintf(stderr,
                         "MemTracker pre-check failed for %s: current=%zu + need=%zu >= "
                         "limit=%zu (240 MiB)\n",
                         what, current, bytes, kMemLimitBytes);
            fail("MemTracker pre-check: allocation would reach 240 MiB limit");
        }
        void *p = nullptr;
        if (hipMalloc(&p, bytes) != hipSuccess || !p) fail("hipMalloc failed");
        current += bytes;
        if (current > peak) peak = current;
        ++allocations;
        return p;
    }
    void release(void *p, size_t bytes) {
        if (hipFree(p) != hipSuccess) fail("hipFree failed");
        current -= bytes;
    }
};

template <class T> struct DevBuf {
    T *p = nullptr;
    size_t count = 0;
    MemTracker *tracker = nullptr;
    DevBuf() = default;
    DevBuf(MemTracker &t, size_t n, const char *what) : count(n), tracker(&t) {
        p = static_cast<T *>(t.alloc(n * sizeof(T), what));
    }
    ~DevBuf() {
        if (p) tracker->release(p, count * sizeof(T));
    }
    DevBuf(const DevBuf &) = delete;
    DevBuf &operator=(const DevBuf &) = delete;
    DevBuf(DevBuf &&o) noexcept : p(o.p), count(o.count), tracker(o.tracker) {
        o.p = nullptr;
        o.count = 0;
        o.tracker = nullptr;
    }
    DevBuf &operator=(DevBuf &&o) noexcept {
        if (this != &o) {
            if (p) tracker->release(p, count * sizeof(T));
            p = o.p;
            count = o.count;
            tracker = o.tracker;
            o.p = nullptr;
            o.count = 0;
            o.tracker = nullptr;
        }
        return *this;
    }
};

struct HostShape {
    unsigned m = 0, blocks = 0;
    std::vector<u16> act_vals;    // [m*k]
    std::vector<float> act_planes; // [2*m*blocks]: plane0 mx_group_scale, plane1 scale
    std::vector<u32> jobs;        // [6*m]
    std::vector<float> routes;    // [6*m]
    std::vector<ExpertTile> tiles;
    size_t out_bytes = 0, mid_bytes = 0, scale_bytes = 0, jobs_bytes = 0, routes_bytes = 0,
           tiles_bytes = 0;
};

HostShape build_host_shape(unsigned m, bool skewed, uint64_t seed) {
    HostShape h;
    h.m = m;
    h.blocks = kBlocks;
    Rng rng(seed + (skewed ? 0x1000ull : 0ull));
    h.act_vals.resize(size_t(m) * kK);
    h.act_planes.resize(size_t(2) * m * kBlocks);
    for (unsigned row = 0; row < m; ++row) {
        for (unsigned b = 0; b < kBlocks; ++b) {
            float peak = 0.25f + 1.75f * rng.unit();
            float sc = activation_scale(fmaxf(peak, 1.e-4f));
            float inv = inverse_activation_scale(sc);
            size_t base = (size_t(row) * kBlocks + b) * 32;
            for (unsigned j = 0; j < 32; ++j) {
                float x = (2.0f * rng.unit() - 1.0f) * peak;
                h.act_vals[base + j] = round_e4m3(x * inv);
            }
            size_t si = size_t(row) * kBlocks + b;
            h.act_planes[si] = mx_group_scale(sc);
            h.act_planes[size_t(m) * kBlocks + si] = sc;
        }
    }
    // Routing: each token gets 6 distinct experts.
    std::vector<u32> counts(kE, 0);
    std::vector<u32> slot_expert(size_t(6) * m);
    for (unsigned r = 0; r < m; ++r) {
        u32 e[6];
        if (!skewed) {
            for (unsigned j = 0; j < 6; ++j) e[j] = (6u * r + j) % kE;
        } else {
            e[0] = r % 8;
            e[1] = (r + 3) % 8;
            e[2] = 8 + (r % 64);
            e[3] = 8 + ((r + 17) % 64);
            e[4] = 72 + (r % 312);
            e[5] = 72 + ((r + 1) % 312);
        }
        for (unsigned j = 0; j < 6; ++j) {
            slot_expert[size_t(6) * r + j] = e[j];
            ++counts[e[j]];
        }
    }
    std::vector<u32> offsets(kE + 1, 0);
    for (unsigned e = 0; e < kE; ++e) offsets[e + 1] = offsets[e] + counts[e];
    h.jobs.resize(size_t(6) * m);
    h.routes.resize(size_t(6) * m);
    std::vector<u32> cursor(offsets.begin(), offsets.end() - 1);
    for (unsigned r = 0; r < m; ++r)
        for (unsigned j = 0; j < 6; ++j) {
            u32 slot = 6u * r + j;
            u32 e = slot_expert[slot];
            h.jobs[cursor[e]++] = slot;
            h.routes[slot] = 1.0f / 6.0f;
        }
    for (unsigned e = 0; e < kE; ++e)
        for (u32 pos = offsets[e]; pos < offsets[e + 1]; pos += 64) {
            u32 rows = offsets[e + 1] - pos < 64 ? offsets[e + 1] - pos : 64;
            h.tiles.push_back(ExpertTile{e, pos, rows});
        }
    if (offsets[kE] != 6u * m) fail("routing CSR total mismatch");
    h.out_bytes = size_t(m) * kK * 2 + size_t(2) * m * kBlocks * 4;
    h.mid_bytes = size_t(6) * m * kH * 2;
    h.scale_bytes = size_t(6) * m * (kH / 32) * 4;
    h.jobs_bytes = h.jobs.size() * sizeof(u32);
    h.routes_bytes = h.routes.size() * sizeof(float);
    h.tiles_bytes = h.tiles.size() * sizeof(ExpertTile);
    return h;
}

struct ShapeDev {
    DevBuf<u8> out;
    DevBuf<u16> mid;
    DevBuf<float> mid_scale;
    DevBuf<u32> jobs;
    DevBuf<float> routes;
    DevBuf<ExpertTile> tiles;
    DevBuf<u32> count;
    BenchParams bp{};
    unsigned grid_y = 1;
    ShapeDev() = default;
    ShapeDev(ShapeDev &&) noexcept = default;
    ShapeDev &operator=(ShapeDev &&) noexcept = default;
    ShapeDev(const ShapeDev &) = delete;
    ShapeDev &operator=(const ShapeDev &) = delete;
};

ShapeDev alloc_shape(MemTracker &tr, const HostShape &h, const DevBuf<hm_expert_u2> &table) {
    ShapeDev d;
    d.out = DevBuf<u8>(tr, h.out_bytes, "out");
    d.mid = DevBuf<u16>(tr, size_t(6) * h.m * kH, "mid");
    d.mid_scale = DevBuf<float>(tr, size_t(6) * h.m * (kH / 32), "mid_scale");
    d.jobs = DevBuf<u32>(tr, h.jobs.size(), "jobs");
    d.routes = DevBuf<float>(tr, h.routes.size(), "routes");
    d.tiles = DevBuf<ExpertTile>(tr, h.tiles.size(), "tiles");
    d.count = DevBuf<u32>(tr, 1, "count");
    check(hipMemcpy(d.out.p, h.act_vals.data(), size_t(h.m) * kK * 2, hipMemcpyHostToDevice));
    check(hipMemcpy(d.out.p + size_t(h.m) * kK * 2, h.act_planes.data(),
                    size_t(2) * h.m * kBlocks * 4, hipMemcpyHostToDevice));
    check(hipMemcpy(d.jobs.p, h.jobs.data(), h.jobs_bytes, hipMemcpyHostToDevice));
    check(hipMemcpy(d.routes.p, h.routes.data(), h.routes_bytes, hipMemcpyHostToDevice));
    check(hipMemcpy(d.tiles.p, h.tiles.data(), h.tiles_bytes, hipMemcpyHostToDevice));
    u32 count = u32(h.tiles.size());
    check(hipMemcpy(d.count.p, &count, sizeof(u32), hipMemcpyHostToDevice));
    d.grid_y = count;
    d.bp.m = h.m;
    d.bp.k = kK;
    d.bp.hidden = kH;
    d.bp.experts = kE;
    d.bp.out = reinterpret_cast<hm_bf16 *>(d.out.p);
    d.bp.mid = d.mid.p;
    d.bp.mid_scale = d.mid_scale.p;
    d.bp.jobs = d.jobs.p;
    d.bp.routes = d.routes.p;
    d.bp.tiles = d.tiles.p;
    d.bp.count = d.count.p;
    d.bp.routed = table.p;
    return d;
}

void launch_kernel(bool phased, const BenchParams &bp, dim3 grid, u32 *err) {
    if (phased)
        w13_bm64_kernel<true><<<grid, 256, 0, 0>>>(bp, err);
    else
        w13_bm64_kernel<false><<<grid, 256, 0, 0>>>(bp, err);
    check(hipGetLastError());
}

struct ParityReport {
    size_t bytes_compared = 0;
    size_t poison_remaining = 0;
};

ParityReport check_parity(const HostShape &h, ShapeDev &d, DevBuf<u32> &d_err) {
    const size_t mid_n = size_t(6) * h.m * kH;
    const size_t msc_n = size_t(6) * h.m * (kH / 32);
    const dim3 grid((kH + 63) / 64, d.grid_y);
    std::vector<u16> mid_a(mid_n), mid_b(mid_n);
    std::vector<float> msc_a(msc_n), msc_b(msc_n);
    u32 err_a = 0, err_b = 0;
    auto run_arm = [&](bool phased, std::vector<u16> &mid_out, std::vector<float> &msc_out,
                       u32 &err_out) {
        check(hipMemsetAsync(d.mid.p, 0xA5, h.mid_bytes, 0));
        check(hipMemsetAsync(d.mid_scale.p, 0xA5, h.scale_bytes, 0));
        check(hipMemsetAsync(d_err.p, 0, sizeof(u32), 0));
        launch_kernel(phased, d.bp, grid, d_err.p);
        check(hipMemcpy(mid_out.data(), d.mid.p, h.mid_bytes, hipMemcpyDeviceToHost));
        check(hipMemcpy(msc_out.data(), d.mid_scale.p, h.scale_bytes, hipMemcpyDeviceToHost));
        check(hipMemcpy(&err_out, d_err.p, sizeof(u32), hipMemcpyDeviceToHost));
    };
    run_arm(false, mid_a, msc_a, err_a);
    run_arm(true, mid_b, msc_b, err_b);
    if (err_a != 0 || err_b != 0) fail("device error during parity check");
    if (std::memcmp(mid_a.data(), mid_b.data(), h.mid_bytes) != 0 ||
        std::memcmp(msc_a.data(), msc_b.data(), h.scale_bytes) != 0)
        fail("0-ULP parity mismatch between Arm A and Arm B");
    // Poison coverage: every mid BF16 is an E4M3-grid value and every
    // mid_scale is a power of two, so neither can equal the 0xA5 poison.
    ParityReport rep;
    rep.bytes_compared = h.mid_bytes + h.scale_bytes;
    for (u16 v : mid_a)
        if (v == 0xA5A5u) ++rep.poison_remaining;
    for (float v : msc_a)
        if (bits_of(v) == 0xA5A5A5A5u) ++rep.poison_remaining;
    if (rep.poison_remaining != 0) fail("poison bytes remain after launch");
    return rep;
}

struct TimingStats {
    float median_ms = 0, min_ms = 0, max_ms = 0;
    std::vector<float> samples;
};

TimingStats summarize(std::vector<float> samples) {
    TimingStats st;
    st.samples = std::move(samples);
    std::sort(st.samples.begin(), st.samples.end());
    const size_t n = st.samples.size();
    st.min_ms = st.samples.front();
    st.max_ms = st.samples.back();
    st.median_ms = (n % 2) ? st.samples[n / 2]
                           : 0.5f * (st.samples[n / 2 - 1] + st.samples[n / 2]);
    return st;
}

} // namespace w13bench

int main(int argc, char **argv) {
    using namespace w13bench;
    int reps = 10, warmup = 2, flush_mb = 64;
    unsigned arena_experts = 20;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--reps" && i + 1 < argc)
            reps = std::atoi(argv[++i]);
        else if (a == "--warmup" && i + 1 < argc)
            warmup = std::atoi(argv[++i]);
        else if (a == "--flush-mb" && i + 1 < argc)
            flush_mb = std::atoi(argv[++i]);
        else if (a == "--arena-experts" && i + 1 < argc)
            arena_experts = unsigned(std::atoi(argv[++i]));
        else
            fail("usage: w13_bm64_v2_bench [--reps 10] [--warmup 2] [--flush-mb 64]");
    }
    if (reps < 1 || warmup < 0 || flush_mb < 1 || arena_experts < 1 || arena_experts > kE)
        fail("invalid option value");

    const unsigned m_list[3] = {1024, 2048, 4096};
    const size_t flush_bytes = size_t(flush_mb) << 20;
    // Worst-case MemTracker pre-check before any allocation.
    {
        size_t plan = size_t(arena_experts) * kExpertStride + flush_bytes + 4096;
        for (unsigned m : m_list) {
            plan += size_t(m) * kK * 2 + size_t(2) * m * kBlocks * 4; // out
            plan += size_t(6) * m * kH * 2;                           // mid
            plan += size_t(6) * m * (kH / 32) * 4;                    // mid_scale
            plan += size_t(2) * 6 * m * 4;                            // jobs + routes
            plan += size_t(kE + (6 * m + 63) / 64 + 8) * sizeof(ExpertTile);
        }
        if (plan >= kMemLimitBytes) {
            std::fprintf(stderr,
                         "MemTracker pre-check: worst-case plan %zu B >= 240 MiB (%zu B)\n",
                         plan, kMemLimitBytes);
            fail("MemTracker pre-check failed");
        }
    }

    hipDeviceProp_t prop{};
    check(hipGetDeviceProperties(&prop, 0));
    std::string arch(prop.gcnArchName);
    if (arch.rfind("gfx1151", 0) != 0) fail("device does not match gfx1151");
    check(hipSetDevice(0));

    hipFuncAttributes attr_a{}, attr_b{};
    check(hipFuncGetAttributes(&attr_a,
                               reinterpret_cast<const void *>(&w13_bm64_kernel<false>)));
    check(hipFuncGetAttributes(&attr_b,
                               reinterpret_cast<const void *>(&w13_bm64_kernel<true>)));
    if (!(attr_a.sharedSizeBytes >= 52608 && attr_a.sharedSizeBytes <= 52736))
        fail("Arm A static LDS is not 52,608 B");
    if (!(attr_b.sharedSizeBytes >= 35072 && attr_b.sharedSizeBytes <= 43520))
        fail("Arm B static LDS exceeds 43,520 B");
    if (attr_a.localSizeBytes != 0 || attr_b.localSizeBytes != 0)
        fail("unexpected private scratch / spills");
    if (attr_a.maxThreadsPerBlock < 256 || attr_b.maxThreadsPerBlock < 256)
        fail("unexpected maxThreadsPerBlock");

    hipEvent_t ev_begin, ev_end;
    check(hipEventCreate(&ev_begin));
    check(hipEventCreate(&ev_end));

    MemTracker tracker;
    std::printf(
        "{\"bench\":\"w13_bm64_v2_bench\",\"target\":\"%s\",\"reps\":%d,\"warmup\":%d,"
        "\"flush_mb\":%d,\"arena_experts\":%u,\"mem_limit_mib\":240,"
        "\"shared_stock\":%zu,\"shared_v2\":%zu,\"regs_stock\":%d,\"regs_v2\":%d,"
        "\"private_stock\":%zu,\"private_v2\":%zu,\"max_threads_stock\":%d,"
        "\"max_threads_v2\":%d,\"device\":\"%s\"}\n",
        arch.c_str(), reps, warmup, flush_mb, arena_experts, attr_a.sharedSizeBytes,
        attr_b.sharedSizeBytes, attr_a.numRegs, attr_b.numRegs, attr_a.localSizeBytes,
        attr_b.localSizeBytes, attr_a.maxThreadsPerBlock, attr_b.maxThreadsPerBlock,
        prop.name);

    // Bounded weight arena + aliased 384-expert descriptor table.
    const size_t arena_bytes = size_t(arena_experts) * kExpertStride;
    DevBuf<u8> arena(tracker, arena_bytes, "weights_arena");
    {
        Rng rng(0xa5a5a5a5ull);
        std::vector<u8> host_arena(arena_bytes);
        for (auto &b : host_arena) b = u8(rng.u32v());
        check(hipMemcpy(arena.p, host_arena.data(), arena_bytes, hipMemcpyHostToDevice));
    }
    std::vector<hm_expert_u2> table_host(kE);
    for (unsigned e = 0; e < kE; ++e) {
        size_t slot = e % arena_experts;
        u8 *base = arena.p + slot * kExpertStride;
        const u8 *w1d = base;
        const u8 *w3d = base + kMatrixDataBytes;
        const u32 *w1c = reinterpret_cast<const u32 *>(base + 2 * kMatrixDataBytes);
        const u32 *w3c = reinterpret_cast<const u32 *>(base + 2 * kMatrixDataBytes +
                                                        kMatrixCodeBytes);
        hm_scales2 s1{w1c, kLut, nullptr, nullptr, nullptr};
        hm_scales2 s3{w3c, kLut, nullptr, nullptr, nullptr};
        table_host[e].w1 = hm_weights_u2{w1d, s1};
        table_host[e].w3 = hm_weights_u2{w3d, s3};
        table_host[e].w2 = table_host[e].w1;
    }
    DevBuf<hm_expert_u2> table(tracker, kE, "expert_table");
    check(hipMemcpy(table.p, table_host.data(), sizeof(hm_expert_u2) * kE,
                    hipMemcpyHostToDevice));
    DevBuf<uint4> flush_buf(tracker, flush_bytes / 16, "flush");
    check(hipMemset(flush_buf.p, 0x5a, flush_bytes));
    DevBuf<unsigned> flush_sink(tracker, 256, "flush_sink");
    DevBuf<u32> d_err(tracker, 1, "device_error");
    const unsigned flush_blocks = 80;

    // Phase 1: full 0-ULP parity for every shape BEFORE any timing.
    for (unsigned m : m_list) {
        for (int routing = 0; routing < 2; ++routing) {
            bool skewed = (routing == 1);
            const char *rname = skewed ? "skewed" : "balanced";
            HostShape h = build_host_shape(m, skewed, 0xc4b0000ull + m);
            ShapeDev d = alloc_shape(tracker, h, table);
            ParityReport rep = check_parity(h, d, d_err);
            std::printf(
                "{\"parity\":\"ok\",\"routing\":\"%s\",\"M\":%u,\"K\":%u,\"H\":%u,"
                "\"E\":%u,\"tiles\":%u,\"bytes_compared\":%zu,\"poison_remaining\":%zu,"
                "\"poison_byte\":\"0xA5\"}\n",
                rname, m, kK, kH, kE, unsigned(h.tiles.size()), rep.bytes_compared,
                rep.poison_remaining);
        }
    }
    std::printf("{\"parity_phase\":\"complete\"}\n");

    // Phase 2: interleaved AB/BA timing, reps samples per arm.
    for (unsigned m : m_list) {
        for (int routing = 0; routing < 2; ++routing) {
            bool skewed = (routing == 1);
            const char *rname = skewed ? "skewed" : "balanced";
            HostShape h = build_host_shape(m, skewed, 0xc4b0000ull + m);
            ShapeDev d = alloc_shape(tracker, h, table);
            const dim3 grid((kH + 63) / 64, d.grid_y);
            const unsigned n_vec = unsigned(flush_bytes / 16);
            auto timed_run = [&](bool phased) -> float {
                check(hipMemsetAsync(d.mid.p, 0xA5, h.mid_bytes, 0));
                check(hipMemsetAsync(d.mid_scale.p, 0xA5, h.scale_bytes, 0));
                check(hipMemsetAsync(d_err.p, 0, sizeof(u32), 0));
                flush_kernel<<<flush_blocks, 256, 0, 0>>>(flush_buf.p, flush_sink.p, n_vec);
                check(hipGetLastError());
                check(hipEventRecord(ev_begin, 0));
                launch_kernel(phased, d.bp, grid, d_err.p);
                check(hipEventRecord(ev_end, 0));
                check(hipEventSynchronize(ev_end));
                float ms = 0.f;
                check(hipEventElapsedTime(&ms, ev_begin, ev_end));
                if (!(ms > 0.f && std::isfinite(ms))) fail("invalid HIP elapsed time");
                return ms;
            };
            for (int i = 0; i < warmup; ++i) {
                (void)timed_run(false);
                (void)timed_run(true);
            }
            std::vector<float> samples_a, samples_b;
            samples_a.reserve(size_t(reps));
            samples_b.reserve(size_t(reps));
            for (int r = 0; r < reps; ++r) {
                if (r % 2 == 0) {
                    samples_a.push_back(timed_run(false));
                    samples_b.push_back(timed_run(true));
                } else {
                    samples_b.push_back(timed_run(true));
                    samples_a.push_back(timed_run(false));
                }
            }
            u32 final_err = 0;
            check(hipMemcpy(&final_err, d_err.p, sizeof(u32), hipMemcpyDeviceToHost));
            if (final_err != 0) fail("device error after timing runs");
            const double useful_flops = 24.0 * double(m) * kH * kK;
            auto emit = [&](const char *name, TimingStats st) {
                std::printf(
                    "{\"kernel\":\"%s\",\"routing\":\"%s\",\"M\":%u,\"K\":%u,\"H\":%u,"
                    "\"E\":%u,\"tiles\":%u,\"useful_GFLOP\":%.6f,\"median_ms\":%.7g,"
                    "\"min_ms\":%.7g,\"max_ms\":%.7g,\"TFLOPS\":%.6f,\"samples_ms\":[",
                    name, rname, m, kK, kH, kE, unsigned(h.tiles.size()),
                    useful_flops / 1e9, st.median_ms, st.min_ms, st.max_ms,
                    useful_flops / (double(st.median_ms) * 1e9));
                for (size_t i = 0; i < st.samples.size(); ++i)
                    std::printf("%s%.7g", i ? "," : "", st.samples[i]);
                std::printf("]}\n");
            };
            emit("armA_stock", summarize(std::move(samples_a)));
            emit("armB_v2", summarize(std::move(samples_b)));
        }
    }
    std::printf(
        "{\"mem_peak_bytes\":%zu,\"mem_peak_mib\":%.3f,\"mem_allocations\":%zu,"
        "\"mem_current_bytes\":%zu}\n",
        tracker.peak, double(tracker.peak) / (1024.0 * 1024.0), tracker.allocations,
        tracker.current);
    check(hipEventDestroy(ev_begin));
    check(hipEventDestroy(ev_end));
    if (tracker.current != 0) fail("memory leak detected");
    std::puts("{\"correct\":true}");
    return 0;
}
