#include "common.hpp"
#include "packed.hpp"
#include "grouped.hpp"
#include "selection.hpp"
#include "variants.hpp"
#include "router.hpp"
#include <hip/hip_cooperative_groups.h>
#include <algorithm>
#include <cstdlib>
#include <iterator>
#include <type_traits>

#ifndef HM_TIER1_EAGER_FUSIONS
#define HM_TIER1_EAGER_FUSIONS 0
#endif

namespace {
using namespace hm;

enum class Tier1Gate : uint8_t { Default = 0, Enabled = 1, Invalid = 2 };

Tier1Gate parse_tier1_gate(const char *v) {
    if (!v || (v[0] == '0' && v[1] == '\0')) return Tier1Gate::Default;
    if (v[0] == '1' && v[1] == '\0')
        return HM_TIER1_EAGER_FUSIONS ? Tier1Gate::Enabled : Tier1Gate::Invalid;
    return Tier1Gate::Invalid;
}

Tier1Gate tier1_fusions_gate() {
    static const Tier1Gate gate = parse_tier1_gate(std::getenv("HALOMESH_TIER1_FUSIONS"));
    return gate;
}
using Eight = unsigned short __attribute__((ext_vector_type(8)));
using Fragment = BfFragment;
using Acc = float __attribute__((ext_vector_type(8)));
using Words4 = unsigned __attribute__((ext_vector_type(4)));
using Pair = _Float16 __attribute__((ext_vector_type(2)));
using FourFloat = float __attribute__((ext_vector_type(4)));
using F32x8 = float __attribute__((ext_vector_type(8)));
using F32x16 = float __attribute__((ext_vector_type(16)));
template <class X> struct ActType {
    using Strip = Eight;
    using Frag = Fragment;
};
template <> struct ActType<float> {
    using Strip = F32x8;
    using Frag = F32x16;
};
// Two 16-byte loads keep the public 16-byte input alignment contract.
__device__ __forceinline__ F32x8 load_f32_8(const float *p) {
    FourFloat lo = load<FourFloat>(p), hi = load<FourFloat>(p + 4);
    F32x8 v{};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = lo[i];
        v[4 + i] = hi[i];
    }
    return v;
}
__device__ __forceinline__ F32x16 load_f32_16(const float *p) {
    F32x16 v{};
    F32x8 lo = load_f32_8(p), hi = load_f32_8(p + 8);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = lo[i];
        v[8 + i] = hi[i];
    }
    return v;
}

// Internal launch arguments keep all base fields accessible. Shared-only
// launches take the original base and never touch the routed table.
template <class Base> struct U2 : Base {
    const hm_expert_u2 *routed;
};

template <bool Shared = false>
__device__ __forceinline__ const auto &expert(const auto &p, unsigned id) {
    if constexpr (!Shared && requires { p.routed; })
        return p.routed[id];
    else
        return p.expert[id];
}

__device__ inline bool valid_matrix(hm_weights w) {
    return w.data && !(reinterpret_cast<uintptr_t>(w.data) & 15) && w.scales;
}
__device__ inline bool valid_matrix(hm_weights_u2 w) { return valid_u2(w); }
__device__ inline bool valid_expert(const auto &w) {
    return valid_matrix(w.w1) && valid_matrix(w.w3) && valid_matrix(w.w2);
}
__device__ inline uint8_t weight_code(hm_weights w, size_t i) { return w.scales[i]; }
__device__ inline uint8_t weight_code(hm_weights_u2 w, size_t i) { return scale2(w.scales, i); }

template <bool EightBit>
__device__ inline float factor(const auto &w, uint32_t row, uint32_t blocks, uint32_t b,
                               uint32_t *err) {
    uint8_t s = weight_code(w, size_t(EightBit ? row / 32 : row) * blocks + b);
    if (s == 255) reject(err);
    return scale(s);
}

template <int Count, class Vector> __device__ inline float peak(Vector v, uint32_t *err) {
    unsigned high = 0;
#pragma unroll
    for (int i = 0; i < Count; i++)
        high = max(high, unsigned(v[i]) & 0x7fff);
    if (high >= 0x7f80) reject(err);
    return fmaxf(1.e-4f, expand(high));
}

// Exact F32 activation magnitude: same min-clamp and nonfinite rejection as
// the BF16 form, without rounding the source through BF16 first.
template <int Count, class Vector>
__device__ inline float peak_f32(const Vector &v, uint32_t *err) {
    unsigned high = 0;
#pragma unroll
    for (int i = 0; i < Count; i++)
        high = max(high, bits(v[i]) & 0x7fffffffu);
    if (high >= 0x7f800000u) reject(err);
    return fmaxf(1.e-4f, real(high));
}

__device__ __forceinline__ Fragment quant_f32_16(const F32x16 &v, float inv) {
    Fragment q;
#pragma unroll
    for (int i = 0; i < 16; ++i) q[i] = round_e4m3(v[i] * inv);
    return q;
}

constexpr unsigned gemv_capacity = 160;
// One extra word for the scale also staggers successive groups across LDS banks.
struct Group {
    Pair pairs[16];
    float scale;
};
static_assert(sizeof(Group) == HM_GROUP_BYTES);

// LLVM folds adjacent fmaf calls on widened FP16 back to dot2acc. Keep the
// two FP32 rounding points explicit before the BF16 gate/up casts.
__device__ inline float strict_fma(float x, float w, float acc) {
    float result;
    asm("v_fma_f32 %0, %1, %2, %3" : "=v"(result) : "v"(x), "v"(w), "v"(acc));
    return result;
}

__device__ __forceinline__ float dot_mxfp4_loaded(const Group &a, Words4 words, float s) {
    float part[4]{};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i == 2) __builtin_amdgcn_sched_barrier(0);
        auto pairs = decode8(words[i]);
#pragma unroll
        for (int j = 0; j < 4; j++) {
            Pair weight = __builtin_bit_cast(Pair, pairs.v[j]);
            part[j] = __builtin_amdgcn_fdot2(a.pairs[4 * i + j], weight, part[j], false);
        }
    }
    return ((part[0] + part[1]) + (part[2] + part[3])) * a.scale * s;
}

template <bool EightBit, bool Strict = false, bool Moe = false,
          bench::Load Policy = bench::Load::nt, bool FloatInput = false>
__device__ inline float dot(const Group &a, const auto &w, unsigned col, unsigned blocks, unsigned b,
                            uint32_t *err) {
    size_t offset = (size_t(col) * blocks + b) * (EightBit ? 32 : 16);
    float s = factor<EightBit>(w, col, blocks, b, err);
    float part[4]{};
    bool invalid = false;
    unsigned flags = 0;
#pragma unroll
    for (int h = 0; h < (EightBit ? 2 : 1); h++) {
        auto words = weight_load<Policy, Words4>(w.data, offset + 16 * h);
        if constexpr (!EightBit) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                // Limit live decoded weights to two words in the MoE projections.
                if (Moe && i == 2) __builtin_amdgcn_sched_barrier(0);
                auto pairs = decode8(words[i]);
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    Pair weight = __builtin_bit_cast(Pair, pairs.v[j]);
                    Pair x = a.pairs[4 * i + j];
                    if constexpr (Strict || FloatInput) {
                        // Native F32 uses four independent stripes. Packed dot2
                        // can leave a residue even on exactly representable sums.
                        int stripe = Strict ? 0 : j;
                        part[stripe] = strict_fma(float(x[0]), float(weight[0]), part[stripe]);
                        part[stripe] = strict_fma(float(x[1]), float(weight[1]), part[stripe]);
                    } else
                        part[j] = __builtin_amdgcn_fdot2(x, weight, part[j], false);
                }
            }
        } else if constexpr (Strict) {
#pragma unroll
            for (int i = 0; i < 8; i++) {
                unsigned code = words[i / 2] >> (16 * (i % 2));
                invalid |= (code & 127) == 127 || (code & 0x7f00) == 0x7f00;
                Pair weight = __builtin_bit_cast(Pair, fp8_pair(code));
                Pair x = a.pairs[h * 8 + i];
                part[0] = strict_fma(float(x[0]), float(weight[0]), part[0]);
                part[0] = strict_fma(float(x[1]), float(weight[1]), part[0]);
            }
        } else {
#pragma unroll
            for (int i = 0; i < 4; i++) {
                unsigned word = words[i];
                flags |= fp8_nan_flags(word);
                Pair lo = __builtin_bit_cast(Pair, fp8_fast_pair<false>(word));
                Pair hi = __builtin_bit_cast(Pair, fp8_fast_pair<true>(word));
                int j = 2 * i % 4;
                part[j] = __builtin_amdgcn_fdot2(a.pairs[h * 8 + 2 * i], lo, part[j], false);
                part[j + 1] =
                    __builtin_amdgcn_fdot2(a.pairs[h * 8 + 2 * i + 1], hi, part[j + 1], false);
            }
        }
    }
    if (invalid || (flags & 0x80808080u)) reject(err);
    return ((part[0] + part[1]) + (part[2] + part[3])) * a.scale * s;
}

// A tree sum can change the rounded BF16 projection under cancellation.
template <unsigned Lanes>
__device__ float ordered(float total, float group) {
#pragma unroll
    for (unsigned j = 0; j < Lanes; j++) total += __shfl(group, j, Lanes);
    return total;
}

__device__ hm_weights fp8_group(hm_weights w, size_t g, unsigned n, unsigned blocks) {
    return {w.data + g * n * blocks * 32, w.scales + g * ((n + 31) / 32) * blocks};
}

template <bool Shuffle = false>
__device__ void quant_strip(Group &g, unsigned strip, Eight v, unsigned *err) {
    float high = peak<8>(v, err);
    if constexpr (Shuffle) {
        for (int mask = 2; mask; mask >>= 1)
            high = fmaxf(high, __shfl_xor(high, mask, 4));
    } else
        high = maximum<4>(high);
    float s = activation_scale(high);
    float inv = inverse_activation_scale(s);
    if (!strip) g.scale = s;
#pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
        float lo = expand(round_e4m3(expand(v[2 * j]) * inv));
        float hi = expand(round_e4m3(expand(v[2 * j + 1]) * inv));
        g.pairs[strip * 4 + j] = Pair{_Float16(lo), _Float16(hi)};
    }
}

// Native F32 activation input: E4M3FN / UE8M0 round trip directly from F32,
// preserving signed zero in both the encoded value and the LDS pair.
__device__ void quant_strip(Group &g, unsigned strip, F32x8 v, unsigned *err) {
    float high = peak_f32<8>(v, err);
    high = maximum<4>(high);
    float s = activation_scale(high);
    float inv = inverse_activation_scale(s);
    if (!strip) g.scale = s;
#pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
        float lo = expand(round_e4m3(v[2 * j] * inv));
        float hi = expand(round_e4m3(v[2 * j + 1] * inv));
        g.pairs[strip * 4 + j] = Pair{_Float16(lo), _Float16(hi)};
    }
}

// Eight waves amortize the long activation row over twice as many outputs.
template <bool Fused, unsigned Lanes>
constexpr unsigned gemv_threads = Lanes == 32 && !Fused ? 256 : 128;

struct RoutedWeights {
    hm_weights matrices[10];
    unsigned stride;
};

template <bool EightBit, bool Fused, unsigned Lanes, bool Grouped, bench::Load Policy,
          class X, class W>
__global__ void gemv(const X *x, W weights, hm_weights up, void *y, hm_dtype_t type,
                     unsigned n, unsigned blocks, uint32_t *err) {
    extern __shared__ Group a[];
    hm_weights w;
    if constexpr (std::is_same_v<W, RoutedWeights>) {
        static_assert(!EightBit && !Grouped && !Fused && std::is_same_v<X, float>);
        const size_t g = blockIdx.y;
        x += g * weights.stride;
        w = weights.matrices[g];
        y = static_cast<float *>(y) + g * n;
    } else if constexpr (std::is_same_v<W, ProjectionBatch>) {
        static_assert(!EightBit && !Grouped && !Fused && std::is_same_v<X, float>);
        const auto &job = weights.items[blockIdx.y];
        x += size_t(job.start) * blocks * 32;
        y = static_cast<float *>(y) + size_t(job.start) * n;
        w = job.w;
    } else {
        w = weights;
    }
    if constexpr (Grouped) {
        size_t g = blockIdx.y;
        x += g * blocks * 32;
        w = fp8_group(w, g, n, blocks);
        y = static_cast<hm_bf16 *>(y) + g * n;
        type = HM_BF16;
    }
    constexpr unsigned threads = gemv_threads<Fused, Lanes>;
    unsigned col = blockIdx.x * (threads / Lanes) + threadIdx.x / Lanes;
    unsigned lane = threadIdx.x % Lanes;
    float gate = 0, value = 0;
    const bool stagger = EightBit && !Fused && Lanes == 32 && blocks >= 128 &&
                         blocks <= gemv_capacity && !(blocks % 64);
    for (unsigned start = 0; start < blocks; start += gemv_capacity) {
        unsigned count = min(gemv_capacity, blocks - start);
        for (unsigned j = threadIdx.x; j < count * 4; j += threads) {
            if constexpr (std::is_same_v<X, float>) {
                F32x8 v = load_f32_8(x + start * 32 + j * 8);
                quant_strip(a[j / 4], j % 4, v, err);
            } else {
                Eight v = load<Eight>(x + start * 32 + j * 8);
                quant_strip(a[j / 4], j % 4, v, err);
            }
        }
        sync_lds();
        if (col < n) {
            if constexpr (Fused) {
                for (unsigned first = 0; first < count; first += Lanes) {
                    unsigned b = first + lane;
                    float g = b < count ? dot<false, true>(a[b], w, col, blocks, start + b, err) : 0.f;
                    float u = b < count ? dot<false, true>(a[b], up, col, blocks, start + b, err) : 0.f;
                    gate = ordered<Lanes>(gate, g);
                    value = ordered<Lanes>(value, u);
                }
            } else if (stagger) {
                const unsigned tiles = count / 32;
                const unsigned tshift = (col / 16) % tiles;
                const unsigned lshift = ((col / 2) & 3) * 8;
                for (unsigned it = 0; it < tiles; ++it) {
                    unsigned tile = it + tshift;
                    if (tile >= tiles) tile -= tiles;
                    unsigned b = tile * 32 + ((lane + lshift) & 31);
                    gate += dot<EightBit, false, false, Policy>(a[b], w, col, blocks, b, err);
                }
            } else {
                for (unsigned b = lane; b < count; b += Lanes)
                    gate += dot<EightBit, false, false, Policy, std::is_same_v<X, float>>(
                        a[b], w, col, blocks, start + b, err);
            }
        }
        if (start + count < blocks) sync_lds();
    }
    if constexpr (!Fused) {
        gate = sum_wave<Lanes>(gate);
    }
    if (!lane && col < n) {
        if constexpr (Fused) {
            if (!isfinite(expand(bf16(gate))) || !isfinite(expand(bf16(value)))) reject(err);
            gate = projected_swiglu(gate, value);
        }
        store(y, type, col, gate, err);
    }
}

__device__ const uint8_t *packed_group(const uint8_t *x, size_t group, unsigned blocks) {
    return x + group * (blocks / 16) * HM_WINDOW_BYTES;
}
__device__ Eight activation_strip(const hm_bf16 *x, size_t i) { return load<Eight>(x + i); }
__device__ Eight activation_strip(const uint8_t *x, size_t i) {
    return __builtin_bit_cast(Eight, attention_strip(x, i));
}
__device__ F32x8 activation_strip(const float *x, size_t i) { return load_f32_8(x + i); }

// For a nonzero E4M3 activation with exponent e, every product with
// E2M1 is a multiple of 2^(max(e,-6)-4). A zero imposes no constraint.
// Take the minimum over the 32 activations before scaling the dot.
__device__ inline float mx_spacing(unsigned short q) {
    unsigned exp = (q >> 7) & 255u;
    if (!(q & 0x7fffu)) return 16.f;
    return real(((exp < 121 ? 121 : exp) - 4u) << 23);
}

template <unsigned Count, class V>
__device__ inline float mx_min_spacing(V q) {
    float step = 16.f;
#pragma unroll
    for (unsigned j = 0; j < Count; ++j) step = fminf(step, mx_spacing(q[j]));
    return step;
}

// The gather prepares both WMMA fragments once for all 16-column tiles.
struct alignas(16) UpBlock {
    hm_bf16 q[32];
    float scale, step;
};
static_assert(sizeof(UpBlock) <= 32 * sizeof(float));

__global__ void gather_up(const float *x, ExpertGather plan, unsigned k, bool pack, unsigned *err) {
    const unsigned row = blockIdx.x, src = plan.indices[row];
    if (src >= plan.source_rows) reject(err, HM_INVALID_ARGUMENT);
    for (unsigned i = threadIdx.x; i < k; i += blockDim.x) {
        const size_t dst = size_t(row) * k + i;
        float v = src < plan.source_rows ? x[size_t(src) * k + i] : 0.f;
        plan.raw[dst] = v;
        if (!pack) continue;
        if ((bits(v) & 0x7fffffffu) >= 0x7f800000u) reject(err);
        float sx = activation_scale(fmaxf(1.e-4f, maximum<32>(fabsf(v))));
        auto &block = static_cast<UpBlock *>(plan.scratch)[dst / 32];
        const auto q = round_e4m3(v * inverse_activation_scale(sx));
        block.q[i % 32] = q;
        const float step = -maximum<32>(-mx_spacing(q));
        if (!(i % 32)) {
            block.scale = sx;
            block.step = step;
        }
    }
}

__device__ inline Fragment fetch_activation(const UpBlock *x, unsigned row, unsigned half,
                                            unsigned m, unsigned blocks, unsigned z, unsigned) {
    Fragment q{};
    if (row < m) {
        auto *p = x[size_t(row) * blocks + z].q + 16 * half;
        __builtin_memcpy(&q, __builtin_assume_aligned(p, 16), sizeof(q));
    }
    return q;
}

// Each half-wave loads a different half of the same 32-element groups.
template <bool EightBit, class X = hm_bf16> struct Inputs {
    using Act = typename ActType<X>::Frag;
    Act x;
    using Packed = std::conditional_t<EightBit, uint4, uint2>;
    Packed w;
    uint8_t scale;
};

__device__ inline Fragment fetch_activation(const hm_bf16 *x, unsigned row, unsigned half,
                                            unsigned m, unsigned blocks, unsigned z,
                                            unsigned groups) {
    Fragment result{};
    if (row < m) {
        size_t offset = (size_t(row) * groups * blocks + z) * 32 + half * 16;
        __builtin_memcpy(&result, __builtin_assume_aligned(x + offset, 16), sizeof(Fragment));
    }
    return result;
}
__device__ inline Fragment fetch_activation(const uint8_t *x, unsigned row, unsigned half,
                                            unsigned m, unsigned blocks, unsigned z,
                                            unsigned groups) {
    Fragment result{};
    if (row < m) {
        size_t offset = (size_t(row) * groups * blocks + z) * 32 + half * 16;
        BfTile<16>::Halves v{activation_strip(x, offset), activation_strip(x, offset + 8)};
        result = __builtin_bit_cast(Fragment, v);
    }
    return result;
}
__device__ inline F32x16 fetch_activation(const float *x, unsigned row, unsigned half, unsigned m,
                                          unsigned blocks, unsigned z, unsigned groups) {
    F32x16 result{};
    if (row < m) {
        size_t offset = (size_t(row) * groups * blocks + z) * 32 + half * 16;
        result = load_f32_16(x + offset);
    }
    return result;
}

template <bool EightBit, class X>
__device__ inline Inputs<EightBit, X> fetch(const X *x, hm_weights w, unsigned row, unsigned col,
                                            unsigned half, unsigned m, unsigned n, unsigned blocks,
                                            unsigned z, unsigned groups = 1) {
    Inputs<EightBit, X> in{};
    in.x = fetch_activation(x, row, half, m, blocks, z, groups);
    if (col < n) {
        using Packed = typename Inputs<EightBit, X>::Packed;
        size_t pos = (size_t(col) * blocks + z) * 2 + half;
        in.w = load<Packed>(w.data + pos * sizeof(Packed));
        in.scale = w.scales[size_t(EightBit ? col / 32 : col) * blocks + z];
    }
    return in;
}

template <bool EightBit, bool IntegerDot = false>
__device__ inline Fragment decode_weight(typename Inputs<EightBit>::Packed packed, unsigned *err) {
    if constexpr (!EightBit) {
        BfPairs pairs[]{fp4_bf16<false, IntegerDot>(packed.x), fp4_bf16<true, IntegerDot>(packed.x),
                        fp4_bf16<false, IntegerDot>(packed.y), fp4_bf16<true, IntegerDot>(packed.y)};
        return __builtin_bit_cast(Fragment, pairs);
    } else {
        auto words = __builtin_bit_cast(Words4, packed);
        BfPairs pairs[4];
        unsigned flags = 0;
#pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            flags |= fp8_nan_flags(words[i]);
            pairs[i] = fp8_bf16x4(words[i]);
        }
        if (flags & 0x80808080) reject(err);
        return __builtin_bit_cast(Fragment, pairs);
    }
}

// Remove fractional WMMA residues at the K32 boundary, before either
// scale and without changing the FP32 accumulation across groups.
__device__ inline float mx_f32_partial(float part, float step) {
    return __builtin_rintf(part * inverse_activation_scale(step)) * step;
}

// A wave holds the activation rows and 16 weight columns in registers.
// Split K within one block so each group is decoded once, with no atomics
// or global workspace. Both half-waves need identical WMMA fragments.
template <bool EightBit, unsigned Waves, unsigned Bands, class X, class W>
__global__ void small_gemm(const X *x, W weights, void *y, hm_dtype_t type, unsigned m,
                           unsigned n, unsigned blocks, uint32_t *err) {
    unsigned tx = threadIdx.x, wave = tx / 32, half = tx / 16 % 2, lane = tx % 16;
    unsigned row = blockIdx.y * (16 * Bands), col = blockIdx.x * 16 + lane;
    size_t group = blockIdx.z, groups = gridDim.z;
    hm_weights w;
    if constexpr (std::is_same_v<W, ProjectionBatch>) {
        static_assert(!EightBit && (std::is_same_v<X, float> || std::is_same_v<X, UpBlock>));
        const auto &job = weights.items[group];
        w = job.w;
        x += size_t(job.start) * blocks * (std::is_same_v<X, UpBlock> ? 1 : 32);
        y = static_cast<float *>(y) + size_t(job.start) * n;
        m = job.rows;
        group = 0;
        groups = 1;
    } else {
        w = weights;
    }
    if constexpr (EightBit) {
        if constexpr (std::is_same_v<X, uint8_t>)
            x = packed_group(x, group, blocks);
        else
            x += group * blocks * 32;
        w = fp8_group(w, group, n, blocks);
    }
    Acc total[Bands]{};
    for (unsigned z = wave; z < blocks; z += Waves) {
        auto in = fetch<EightBit, X>(x, w, row + lane, col, half, m, n, blocks, z, groups);
        if (in.scale == 255) reject(err);
        float sw = scale(in.scale);
        Fragment weight = decode_weight<EightBit>(in.w, err);
        Fragment bw = other_half(weight);
#pragma unroll
        for (unsigned b = 0; b < Bands; ++b) {
            if (row + b * 16 >= m) break;
            typename ActType<X>::Frag a =
                b ? fetch_activation(x, row + b * 16 + lane, half, m, blocks, z, groups) : in.x;
            float sx, step = 16.f;
            Fragment q;
            if constexpr (std::is_same_v<X, UpBlock>) {
                const unsigned r = row + b * 16 + lane;
                sx = r < m ? x[size_t(r) * blocks + z].scale : activation_scale(1.e-4f);
                if (r < m) step = x[size_t(r) * blocks + z].step;
                q = a;
            } else {
                float high;
                if constexpr (std::is_same_v<X, float>)
                    high = peak_f32<16>(a, err);
                else
                    high = peak<16>(a, err);
                sx = activation_scale(fmaxf(high, exchange<16>(high)));
                float inv = inverse_activation_scale(sx);
                if constexpr (std::is_same_v<X, float>) {
                    q = quant_f32_16(a, inv);
                    if constexpr (!EightBit) {
                        step = mx_min_spacing<16>(q);
                        step = fminf(step, exchange<16>(step));
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < 16; i++) a[i] = round_e4m3(expand(a[i]) * inv);
                    q = a;
                }
            }
            Fragment ax = other_half(q);
            Acc part = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                half ? ax : q, half ? bw : weight, Acc{});
            part = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                half ? q : ax, half ? weight : bw, part);
#pragma unroll
            for (int i = 0; i < 8; i++) {
                if constexpr (!EightBit && (std::is_same_v<X, float> || std::is_same_v<X, UpBlock>))
                    part[i] = mx_f32_partial(part[i], wmma_scale(step, half, i));
                total[b][i] += part[i] * wmma_scale(sx, half, i) * sw;
            }
        }
    }
    __shared__ float partial[8 * Bands][Waves][32];
#pragma unroll
    for (unsigned b = 0; b < Bands; ++b)
#pragma unroll
        for (int i = 0; i < 8; i++)
            partial[b * 8 + i][wave][tx % 32] = total[b][i];
    sync_lds();
    // Spread the final sums and stores over the whole block.
    for (unsigned i = wave; i < 8 * Bands; i += Waves) {
        unsigned r = row + i * 2 + half;
        if (r < m && col < n) {
            float sum = 0;
#pragma unroll
            for (unsigned j = 0; j < Waves; j++)
                sum += partial[i][j][tx % 32];
            store(y, type, (r * groups + group) * n + col, sum, err);
        }
    }
}

template <unsigned Rows, unsigned Lanes = 4> struct Tile {
    static constexpr unsigned lanes = Lanes;
    __device__ static unsigned scale_row(unsigned c, unsigned) { return c; }
    BfTile<Rows> data;
    float scale[Rows];
    // Stagger scale blocks across the 32 banks when several lanes
    // stage the same weight row at once.
    unsigned padding[32 / Lanes];
};

// Grouped projections can drop every pad. Stagger the weight scale
// banks by K slot instead. Activation scales retain their row indices.
template <unsigned Rows, unsigned Lanes = 4> struct CompactTile {
    static constexpr unsigned lanes = Lanes;
    __device__ static unsigned scale_row(unsigned c, unsigned slot) {
        return weight_scale_row<Lanes>(c, slot);
    }
    BfTile<Rows> data;
    float scale[Rows];
};
static_assert(sizeof(CompactTile<64>) == 64 * 68);

// Keep the next 16 bytes per lane packed in VGPRs while WMMA consumes
// the current decoded panel in LDS.
struct WeightLoad {
    uint4 data;
    unsigned code; // U2 keeps the packed word until the panel is staged.
};

template <bool EightBit, unsigned Lanes = 4>
__device__ WeightLoad fetch_weight(const auto &w, unsigned c, unsigned n, unsigned blocks,
                                    unsigned z) {
    WeightPanel<EightBit, Lanes> pos(threadIdx.x);
    unsigned b = z + pos.block;
    if (c >= n || b >= blocks) return {};
    size_t i = (size_t(c) * blocks + b) * (EightBit ? 2 : 1) + pos.half;
    if constexpr (requires { w.scales.codes; }) {
        static_assert(!EightBit);
        return {load<uint4>(w.data + 16 * i), w.scales.codes[i / 16]};
    } else
        return {load<uint4>(w.data + 16 * i),
                w.scales[size_t(EightBit ? c / 32 : c) * blocks + b]};
}

template <bool EightBit, bool IntegerDot = false, class Panel>
__device__ void stage_weight(Panel *panel, unsigned c, WeightLoad v, unsigned *err,
                             unsigned phase_base = 0,
                             unsigned stages = WeightPanel<EightBit, Panel::lanes>::depth) {
    WeightPanel<EightBit, Panel::lanes> pos(threadIdx.x);
    unsigned slot = pos.block - phase_base;
    if (pos.block < phase_base || slot >= stages) return;
    auto &tile = panel[slot];
    if (v.code == 255) reject(err);
    if (!pos.half) tile.scale[Panel::scale_row(c, slot)] = scale(v.code);
    if constexpr (EightBit) {
        tile.data.put(c, pos.half, decode_weight<true>(v.data, err));
    } else {
        tile.data.put(c, 0, decode_weight<false, IntegerDot>({v.data.x, v.data.y}, err));
        tile.data.put(c, 1, decode_weight<false, IntegerDot>({v.data.z, v.data.w}, err));
    }
}

// The two WMMA halves share one activation scale and one weight scale.
// Add each block in K order, including the last short panel.
template <bool Packed, bool MxF32, class A, class W>
__device__ void accumulate(Acc &total, const A &x, const W &w, unsigned r, unsigned c,
                           unsigned slot = 0) {
    unsigned lane = threadIdx.x % 16, half = threadIdx.x / 16 % 2;
    Acc part{};
#pragma unroll
    for (unsigned h = 0; h < 2; ++h) {
        part = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
            x.data.get(r + lane, h), w.data.get(c, h), part);
        // Limit live fragments only when unpacking the attention input.
        if constexpr (Packed)
            if (!h) asm volatile("" : "+v"(part) : : "memory");
    }
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
        if constexpr (MxF32) part[i] = mx_f32_partial(part[i], x.step[r + 2 * i + half]);
        total[i] += part[i] * x.scale[r + 2 * i + half] * w.scale[W::scale_row(c, slot)];
    }
}

template <bool EightBit, unsigned Cols, class X>
__global__ __launch_bounds__(2 * Cols) void gemm(const X *x, hm_weights w, void *y,
                                                 hm_dtype_t type, unsigned m, unsigned n,
                                                 unsigned blocks, uint32_t *err) {
    constexpr bool packed = std::is_same_v<X, uint8_t>;
    constexpr bool f32in = std::is_same_v<X, float>;
    using StripX = typename ActType<X>::Strip;
    constexpr unsigned depth = WeightPanel<EightBit>::depth, stride = Cols / 2;
    constexpr unsigned stages = depth > 2 ? 2 : depth;
    constexpr unsigned chunks = 64 / stride;
    struct ActTile : Tile<64> { float step[64]; };
    using InputTile = std::conditional_t<f32in && !EightBit, ActTile, Tile<64>>;
    __shared__ InputTile a[stages];
    __shared__ Tile<Cols> weights[stages];
    unsigned t = threadIdx.x, lane = t % 16, half = t / 16 % 2, wave = t / 32;
    auto tile = swizzle(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y,
                        EightBit && Cols == 128 && blocks >= 128);
    unsigned row = tile.row * 64, col = tile.col * Cols, q = t % 4, src = t / 4;
    unsigned ar = wave / (Cols / 32) * 32, bc = wave % (Cols / 32) * 32 + lane;
    size_t group = blockIdx.z, groups = gridDim.z;
    if constexpr (EightBit) {
        if constexpr (packed)
            x = packed_group(x, group, blocks);
        else
            x += group * blocks * 32;
        w = fp8_group(w, group, n, blocks);
    }
    Acc total[2][2]{};
    WeightLoad next_w[2];
    StripX next_x[chunks][depth];
    auto fetch_panel = [&](unsigned z) {
#pragma unroll
        for (unsigned i = 0; i < 2; ++i)
            next_w[i] = fetch_weight<EightBit>(w, col + src + i * stride, n, blocks, z);
#pragma unroll
        for (unsigned i = 0; i < chunks; ++i) {
            unsigned r = row + src + i * stride;
#pragma unroll
            for (unsigned b = 0; b < depth; ++b) {
                size_t off = (r * groups * blocks + z + b) * 32 + 8 * q;
                next_x[i][b] = r < m && z + b < blocks ? activation_strip(x, off) : StripX{};
            }
        }
    };
    fetch_panel(0);
    for (unsigned z = 0; z < blocks; z += depth) {
#pragma unroll
        for (unsigned phase = 0; phase < depth; phase += stages) {
            if (z || phase) sync_lds();
#pragma unroll
            for (unsigned i = 0; i < 2; ++i)
                stage_weight<EightBit>(weights, src + i * stride, next_w[i], err, phase, stages);
#pragma unroll
            for (unsigned i = 0; i < chunks; ++i) {
                unsigned r = src + i * stride;
#pragma unroll
                for (unsigned b = 0; b < stages; ++b) {
                    if constexpr (f32in) {
                        F32x8 v = next_x[i][phase + b];
                        float high = peak_f32<8>(v, err);
                        high = maximum<4>(high);
                        float sx = activation_scale(high);
                        float inv = inverse_activation_scale(sx);
                        if (!q) a[b].scale[r] = sx;
                        Eight qv;
#pragma unroll
                        for (unsigned j = 0; j < 8; ++j) qv[j] = round_e4m3(v[j] * inv);
                        if constexpr (!EightBit) {
                            float step = -maximum<4>(-mx_min_spacing<8>(qv));
                            if (!q) a[b].step[r] = step;
                        }
                        a[b].data.put_strip(r, q, qv);
                    } else {
                        auto v = next_x[i][phase + b];
                        float high = peak<8>(v, err);
                        if constexpr (EightBit && !packed && Cols == 128) {
                            // Keep the wide FP8 tile's original LDS shuffle schedule.
                            for (int mask = 2; mask; mask >>= 1)
                                high = fmaxf(high, __shfl_xor(high, mask, 4));
                        } else
                            high = maximum<4>(high);
                        float sx = activation_scale(high);
                        float inv = inverse_activation_scale(sx);
                        if (!q) a[b].scale[r] = sx;
#pragma unroll
                        for (unsigned j = 0; j < 8; ++j) v[j] = round_e4m3(expand(v[j]) * inv);
                        a[b].data.put_strip(r, q, v);
                    }
                }
            }
            sync_lds();
            if (phase + stages == depth && z + depth < blocks) fetch_panel(z + depth);
#pragma unroll
            for (unsigned b = 0; b < stages; ++b) {
                if (z + phase + b >= blocks) break;
#pragma unroll
                for (unsigned i = 0; i < 2; ++i)
#pragma unroll
                    for (unsigned j = 0; j < 2; ++j) {
                        accumulate<packed, f32in && !EightBit>(
                            total[i][j], a[b], weights[b], ar + 16 * i, bc + 16 * j);
                        if constexpr (packed || (f32in && !EightBit && Cols == 64))
                            asm volatile("" : "+v"(total[i][j]) : : "memory");
                    }
            }
        }
    }
#pragma unroll
    for (unsigned i = 0; i < 2; ++i)
#pragma unroll
        for (unsigned j = 0; j < 2; ++j)
#pragma unroll
            for (unsigned t = 0; t < 8; ++t) {
                unsigned r = row + ar + 16 * i + 2 * t + half, c = col + bc + 16 * j;
                if (r < m && c < n)
                    store(y, type, (r * groups + group) * n + c, total[i][j][t], err);
            }
}

template <bool EightBit, class X, class W>
void launch_small_gemm(hm_context c, const X *x, const W &w, void *y, hm_dtype_t type,
                       unsigned m, unsigned n, unsigned blocks, unsigned groups) {
    auto launch_small = [&]<unsigned Bands>() {
        dim3 small((n + 15) / 16, (m + 16 * Bands - 1) / (16 * Bands), groups);
        if (blocks >= 64 && m <= 32)
            small_gemm<EightBit, 8, Bands>
                <<<small, 256, 0, stream(c)>>>(x, w, y, type, m, n, blocks, c.device_error);
        else
            small_gemm<EightBit, 4, Bands>
                <<<small, 128, 0, stream(c)>>>(x, w, y, type, m, n, blocks, c.device_error);
    };
    if (m > 16)
        launch_small.template operator()<2>();
    else
        launch_small.template operator()<1>();
}

template <bool EightBit, class X>
void launch_gemm(hm_context c, const X *x, hm_weights w, void *y, hm_dtype_t type,
                 unsigned m, unsigned n, unsigned blocks, unsigned groups = 1) {
    auto run = [&]<unsigned Cols>() {
        dim3 grid((n + Cols - 1) / Cols, (m + 63) / 64, groups);
        gemm<EightBit, Cols><<<grid, 2 * Cols, 0, stream(c)>>>(
            x, w, y, type, m, n, blocks, c.device_error);
    };
    unsigned cols = gemm_cols(m, n);
    if (cols == 16) {
        launch_small_gemm<EightBit>(c, x, w, y, type, m, n, blocks, groups);
    } else if (cols == 64)
        run.template operator()<64>();
    else
        run.template operator()<128>();
}

template <bool EightBit, bool Fused, bool Grouped = false, bench::Load Policy = bench::Load::nt,
          class X, class W>
void launch_gemv(hm_context c, const X *x, W w, hm_weights up, void *y, hm_dtype_t type,
                 unsigned n, unsigned blocks, unsigned groups = 1) {
    size_t lds = std::min(blocks, gemv_capacity) * sizeof(Group);
    auto run = [&]<unsigned Lanes>() {
        constexpr unsigned threads = gemv_threads<Fused, Lanes>, cols = threads / Lanes;
        dim3 grid((n + cols - 1) / cols, groups);
        gemv<EightBit, Fused, Lanes, Grouped, Policy, X, W>
            <<<grid, threads, lds, stream(c)>>>(x, w, up, y, type, n, blocks, c.device_error);
    };
    if (blocks < 32)
        run.template operator()<8>();
    else
        run.template operator()<32>();
}

template <bool EightBit, class X>
hm_status_t linear(hm_context c, const X *x, hm_weights w, hm_weights up, void *y,
                   hm_dtype_t type, uint32_t m, uint32_t n, uint32_t k) {
    if (!valid(c) || !aligned(x) || !aligned(w.data) || !w.scales || !valid_output(y, type) || !m ||
        m > 65535 * 32 || !n || n > INT32_MAX || !k || k % 32 ||
        ((up.data || up.scales) && (!aligned(up.data) || !up.scales)))
        return HM_INVALID_ARGUMENT;
    unsigned blocks = k / 32;
    if (!EightBit && up.data) {
        launch_gemv<false, true>(c, x, w, up, y, type, n, blocks);
    } else if (m == 1) {
        launch_gemv<EightBit, false>(c, x, w, up, y, type, n, blocks);
    } else {
        launch_gemm<EightBit>(c, x, w, y, type, m, n, blocks);
    }
    return launched();
}
} // namespace

hm_status_t hm_mxfp4_gemv_bf16(hm_context c, const hm_bf16 *x, hm_weights w, hm_weights up, void *y,
                               hm_dtype_t type, uint32_t n, uint32_t k) {
    return linear<false>(c, x, w, up, y, type, 1, n, k);
}
hm_status_t hm_fp8_ue8m0_gemv_bf16(hm_context c, const hm_bf16 *x, hm_weights w, void *y,
                                   hm_dtype_t type, uint32_t n, uint32_t k) {
    return linear<true>(c, x, w, {}, y, type, 1, n, k);
}
hm_status_t hm_fp8_ue8m0_grouped_gemv_bf16(hm_context c, const hm_bf16 *x, hm_weights w, hm_bf16 *y,
                                           unsigned groups, unsigned n, unsigned k) {
    if (!valid(c) || !aligned(x) || !aligned(w.data) || !w.scales || !aligned(y, 2) ||
        !groups || groups > 65535 || !n || n > INT32_MAX || !k || k % 32 ||
        size_t(groups) * n > PTRDIFF_MAX / k)
        return HM_INVALID_ARGUMENT;
    launch_gemv<true, false, true>(c, x, w, {}, y, HM_BF16, n, k / 32, groups);
    return launched();
}
hm_status_t hm_mxfp4_gemm_wmma_bf16(hm_context c, const hm_bf16 *x, hm_weights w, void *y,
                                    hm_dtype_t type, uint32_t m, uint32_t n, uint32_t k) {
    return linear<false>(c, x, w, {}, y, type, m, n, k);
}
hm_status_t hm_mxfp4_gemv_f32(hm_context c, const float *x, hm_weights w, hm_weights up, void *y,
                              hm_dtype_t type, uint32_t n, uint32_t k) {
    return linear<false>(c, x, w, up, y, type, 1, n, k);
}
hm_status_t hm_mxfp4_routed_gemv_f32(hm_context c, const float *x, const hm_weights *weights,
                                     float *y, unsigned groups, unsigned n, unsigned k,
                                     unsigned input_stride) {
    RoutedWeights batch{};
    if (!valid(c) || !aligned(x) || !weights || !valid_output(y, HM_FP32) ||
        !groups || groups > std::size(batch.matrices) || !n || n > INT32_MAX ||
        !k || k % 32 || (input_stride && input_stride != k)) return HM_INVALID_ARGUMENT;
    for (unsigned i = 0; i < groups; ++i) {
        if (!aligned(weights[i].data) || !weights[i].scales) return HM_INVALID_ARGUMENT;
        batch.matrices[i] = weights[i];
    }
    batch.stride = input_stride;
    launch_gemv<false, false>(c, x, batch, {}, y, HM_FP32, n, k / 32, groups);
    return launched();
}
hm_status_t hm_mxfp4_experts_f32(hm_context c, const float *x, const hm_expert *experts,
                                 const uint32_t *offsets, uint32_t count, float *y, uint32_t rows,
                                 uint32_t n, uint32_t k, uint32_t down) {
    return hm::project_experts_f32(c, x, experts, offsets, count, y, rows, n, k, down, nullptr);
}
hm_status_t hm::project_experts_f32(hm_context c, const float *x, const hm_expert *experts,
                                    const unsigned *offsets, unsigned count, float *y, unsigned rows,
                                    unsigned n, unsigned k, unsigned down, const ExpertGather *gather) {
    if (!valid(c) || !aligned(x) || !valid_output(y, HM_FP32) ||
        !aligned(experts, alignof(hm_expert)) || !aligned(offsets, alignof(uint32_t)) ||
        !count || count > 512 || !rows || rows > 65535 || !k || k % 32 || !n || n > INT32_MAX ||
        down > 1 || offsets[count] < offsets[0] || offsets[count] - offsets[0] != rows)
        return HM_INVALID_ARGUMENT;
    bool pack = false;
    for (unsigned i = 0; i < count; ++i) {
        if (offsets[i+1] < offsets[i]) return HM_INVALID_ARGUMENT;
        if (offsets[i+1] == offsets[i]) continue;
        const unsigned kind = projection_kind(offsets[i+1] - offsets[i]);
        pack |= kind == 1 || kind == 2;
        auto w = down ? experts[i].w2 : experts[i].w1;
        if (!aligned(w.data) || !w.scales) return HM_INVALID_ARGUMENT;
    }
    if (gather) {
        const size_t bytes = size_t(rows) * k * sizeof(float);
        const auto aliases = [&](const void *p) {
            return overlaps(p, bytes, x, size_t(gather->source_rows) * k * sizeof(float)) ||
                   overlaps(p, bytes, y, size_t(rows) * n * sizeof(float)) ||
                   overlaps(p, bytes, gather->indices, rows * sizeof(unsigned));
        };
        if (down || !gather->source_rows || gather->source_rows > 65535 || k > INT32_MAX ||
            !aligned(gather->indices, 4) || !aligned(gather->raw) || !aligned(gather->scratch) ||
            overlaps(gather->raw, bytes, gather->scratch, bytes) ||
            aliases(gather->raw) || aliases(gather->scratch))
            return HM_INVALID_ARGUMENT;
        gather_up<<<rows, 256, 0, stream(c)>>>(x, *gather, k, pack, c.device_error);
        if (launched() != HM_OK) return HM_HIP_ERROR;
        x = gather->raw;
    }
    const unsigned blocks = k / 32;
    auto run = [&](const ProjectionBatch &batch, unsigned jobs, unsigned kind) {
        if (kind == 3) {
            const auto &j = batch.items[0];
            return linear<false>(c, x + size_t(j.start) * k, j.w, {}, y + size_t(j.start) * n,
                                 HM_FP32, j.rows, n, k);
        }
        if (!kind) {
            launch_gemv<false, false>(c, x, batch, {}, y, HM_FP32, n, blocks, jobs);
        } else if (gather) {
            launch_small_gemm<false>(c, static_cast<const UpBlock *>(gather->scratch), batch, y,
                                     HM_FP32, batch.items[0].rows, n, blocks, jobs);
        } else {
            // Every job has the same band count and K partition. Inside
            // the kernel each group uses its own exact row bound.
            launch_small_gemm<false>(c, x, batch, y, HM_FP32, batch.items[0].rows, n, blocks, jobs);
        }
        return launched();
    };
    return projection_batches(experts, offsets, count, down, run);
}
hm_status_t hm_mxfp4_gemm_wmma_f32(hm_context c, const float *x, hm_weights w, void *y,
                                   hm_dtype_t type, uint32_t m, uint32_t n, uint32_t k) {
    return linear<false>(c, x, w, {}, y, type, m, n, k);
}
hm_status_t hm_fp8_ue8m0_gemm_wmma_bf16(hm_context c, const hm_bf16 *x, hm_weights w, void *y,
                                        hm_dtype_t type, uint32_t m, uint32_t n, uint32_t k) {
    return linear<true>(c, x, w, {}, y, type, m, n, k);
}

namespace {
__device__ Pair quant_pair(float v, float &s, unsigned *err) {
    if (!isfinite(v)) reject(err);
    s = activation_scale(fmaxf(maximum<32>(fabsf(v)), 1.e-4f));
    float a = expand(round_e4m3(v * inverse_activation_scale(s)));
    float b = exchange<1>(a);
    return Pair{_Float16(a), _Float16(b)};
}

__device__ void quant_group(float v, Group &dst, unsigned *err) {
    unsigned lane = threadIdx.x % 32;
    float s;
    Pair pair = quant_pair(v, s, err);
    if (!(lane % 2)) dst.pairs[lane / 2] = pair;
    if (!lane) dst.scale = s;
}

// Separate the scales so the 64-byte activations stay 16-byte aligned.
// The scratch budget stays at 68 bytes/group.
struct alignas(16) Strip {
    Pair pairs[4];
};
static_assert(4 * sizeof(Strip) + sizeof(float) == HM_GROUP_BYTES);

__global__ void quant_rows(const hm_bf16 *x, unsigned *g, unsigned count, unsigned *err) {
    unsigned i = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (i >= count) return;
    float s;
    Pair pair = quant_pair(expand(x[size_t(i) * 32 + lane]), s, err);
    if (!(lane % 2))
        g[size_t(i) * 16 + lane / 2] = __builtin_bit_cast(unsigned, pair);
    if (!lane) g[16ull * count + i] = bits(s);
}

template <unsigned M, bool Compressed>
__global__ void rows(const unsigned *a, hm_weights w, hm_scales2 scales, float *y, unsigned n,
                     unsigned blocks, unsigned *err) {
    unsigned row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= n) return;
    size_t count = M * blocks;
    float total[M]{};
    for (unsigned b = lane; b < blocks; b += 32) {
        size_t i = size_t(row) * blocks + b;
        float s = scale(Compressed ? scale2(scales, i) : w.scales[i]);
        auto data = __builtin_nontemporal_load(reinterpret_cast<const Words4 *>(w.data) + i);
        float sums[M]{};
#pragma unroll
        for (int t = 0; t < 4; t++) {
            auto weights = decode8(data[t]);
#pragma unroll
            for (unsigned r = 0; r < M; r++) {
                auto v = load<Strip>(a + size_t(r * blocks + b) * 16 + 4 * t);
#pragma unroll
                for (int j = 0; j < 4; j++)
                    sums[r] = __builtin_amdgcn_fdot2(v.pairs[j],
                                                     __builtin_bit_cast(Pair, weights.v[j]),
                                                     sums[r], false);
            }
        }
#pragma unroll
        for (unsigned r = 0; r < M; r++)
            total[r] += sums[r] * real(a[16 * count + r * blocks + b]) * s;
    }
#pragma unroll
    for (unsigned r = 0; r < M; r++) {
        float v = sum_wave(total[r]);
        if (!lane) store(y, HM_FP32, size_t(r) * n + row, v, err);
    }
}

template <bool Shared, bool Fast = false>
__device__ float projection(const Group *a, const auto &w, unsigned col, unsigned blocks,
                            unsigned *err) {
    float total = 0;
    if constexpr (Fast) {
        // Four output rows per wave. Each lane takes three groups at hidden=768.
        if constexpr (!Shared) {
            unsigned lane8 = threadIdx.x % 8;
            auto fetch_g = [&](unsigned b) {
                return weight_load<bench::Load::nt, Words4>(
                    w.data, (size_t(col) * blocks + b) * 16);
            };
            Words4 cur_w{};
            float cur_s = 0.f;
            if (lane8 < blocks) {
                cur_w = fetch_g(lane8);
                cur_s = factor<false>(w, col, blocks, lane8, err);
            }
            for (unsigned b = lane8; b < blocks; b += 8) {
                Words4 cw = cur_w;
                float cs = cur_s;
                if (b + 8 < blocks) {
                    cur_w = fetch_g(b + 8);
                    cur_s = factor<false>(w, col, blocks, b + 8, err);
                }
                total += dot_mxfp4_loaded(a[b], cw, cs);
            }
        } else {
            for (unsigned b = threadIdx.x % 8; b < blocks; b += 8) {
                const Group input = a[b];
                total += dot<Shared, false, true>(input, w, col, blocks, b, err);
            }
        }
        return sum_wave<8>(total);
    }
    // Strict projections preserve FP32 group order at BF16 boundaries.
    for (unsigned first = 0; first < blocks; first += 32) {
        unsigned b = first + threadIdx.x % 32;
        float v = b < blocks ? dot<Shared, true>(a[b], w, col, blocks, b, err) : 0.f;
        total = ordered<32>(total, v);
    }
    return total;
}
__device__ float finish_hidden(float gate, float up, float route, unsigned *err) {
    if (!isfinite(expand(bf16(gate))) || !isfinite(expand(bf16(up)))) reject(err);
    return expand(bf16(projected_swiglu(gate, up) * route));
}

template <bool Shared, bool Fast>
__device__ float hidden_value(const Group *a, const auto &w, unsigned col, unsigned blocks,
                              float route, unsigned *err) {
    float gate = 0, up = 0;
    if constexpr (Fast) {
        if constexpr (!Shared) {
            unsigned lane = threadIdx.x % 32;
            auto fetch_g = [&](const auto &mat, unsigned b) {
                return weight_load<bench::Load::nt, Words4>(
                    mat.data, (size_t(col) * blocks + b) * 16);
            };
            Words4 w1_cur{}, w3_cur{};
            float s1_cur = 0.f, s3_cur = 0.f;
            if (lane < blocks) {
                w1_cur = fetch_g(w.w1, lane);
                s1_cur = factor<false>(w.w1, col, blocks, lane, err);
                w3_cur = fetch_g(w.w3, lane);
                s3_cur = factor<false>(w.w3, col, blocks, lane, err);
            }
            for (unsigned b = lane; b < blocks; b += 32) {
                Words4 cw1 = w1_cur, cw3 = w3_cur;
                float cs1 = s1_cur, cs3 = s3_cur;
                if (b + 32 < blocks) {
                    w1_cur = fetch_g(w.w1, b + 32);
                    s1_cur = factor<false>(w.w1, col, blocks, b + 32, err);
                    w3_cur = fetch_g(w.w3, b + 32);
                    s3_cur = factor<false>(w.w3, col, blocks, b + 32, err);
                }
                const Group input = a[b];
                gate += dot_mxfp4_loaded(input, cw1, cs1);
                up += dot_mxfp4_loaded(input, cw3, cs3);
            }
        } else {
            for (unsigned b = threadIdx.x % 32; b < blocks; b += 32) {
                const Group input = a[b];
                gate += dot<Shared, false, true>(input, w.w1, col, blocks, b, err);
                up += dot<Shared, false, true>(input, w.w3, col, blocks, b, err);
            }
        }
        gate = sum_wave(gate);
        up = sum_wave(up);
    } else {
        gate = projection<Shared>(a, w.w1, col, blocks, err);
        __builtin_amdgcn_sched_barrier(0);
        up = projection<Shared>(a, w.w3, col, blocks, err);
    }
    return finish_hidden(gate, up, route, err);
}

template <bool Fast>
__global__ __launch_bounds__(128) void persistent(hm_moe p, unsigned *err) {
    auto grid = cooperative_groups::this_grid();
    unsigned t = threadIdx.x, lane = t % 32, wave = t / 32, k = p.k / 32, h = p.hidden / 32;
    auto *a = static_cast<Group *>(p.groups);
    auto *mid = a + p.m * k;
    auto *ready = reinterpret_cast<unsigned *>(mid + p.m * 7 * h);
    if (!blockIdx.x && t < p.m * 7) ready[t] = 0;
    for (unsigned i = blockIdx.x * 4 + wave; i < p.m * k; i += gridDim.x * 4)
        quant_group(expand(p.x[size_t(i) * 32 + lane]), a[i], err);
    grid.sync();

    __shared__ float tile[32];
    for (unsigned i = blockIdx.x; i < p.m * 7 * h; i += gridDim.x) {
        unsigned job = i / h, r = job / 7, slot = job % 7;
        unsigned id = slot == 6 ? p.experts : p.ids[r * 6 + slot];
        if (slot < 6 && id >= p.experts) {
            reject(err, HM_INVALID_ARGUMENT);
            return;
        }
        hm_expert w = p.expert[id];
        float route = slot == 6 ? 1.f : p.routes[r * 6 + slot];
        for (unsigned j = wave; j < 32; j += 4) {
            unsigned col = (i % h) * 32 + j;
            float v = slot == 6 ? hidden_value<true, Fast>(a + r * k, w, col, k, route, err)
                                : hidden_value<false, Fast>(a + r * k, w, col, k, route, err);
            if (!lane) tile[j] = v;
        }
        __syncthreads();
        if (!wave) quant_group(tile[lane], mid[i], err);
        __syncthreads();
        if (!t) __hip_atomic_fetch_add(ready + job, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
    // All producers are resident in this cooperative grid. Consumers can
    // start w2 while slower blocks are still filling later experts.
    for (unsigned i = blockIdx.x * 4 + wave; i < p.m * p.k; i += gridDim.x * 4) {
        unsigned r = i / p.k, col = i % p.k, next = 0;
        float out = 0;
        for (unsigned e = 0; e < 7; e++) {
            unsigned id = p.experts, slot = 6;
#pragma unroll
            for (unsigned j = 0; j < 6; j++) {
                unsigned candidate = p.ids[6 * r + j];
                if (candidate >= next && candidate < id) {
                    id = candidate;
                    slot = j;
                }
            }
            if ((slot == 6) != (e == 6)) {
                reject(err, HM_INVALID_ARGUMENT);
                return;
            }
            unsigned job = r * 7 + slot;
            unsigned spins = 0;
            for (;;) {
                if (__any(__hip_atomic_load(err, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT))) return;
                if (__all(__hip_atomic_load(ready + job, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) == h))
                    break;
                if (++spins == p.poll_limit) {
                    reject(err, HM_TIMEOUT);
                    return;
                }
            }
            next = id + 1;
            auto w = p.expert[id].w2;
            auto *x = mid + job * h;
            float sum = e == 6 ? projection<true, Fast>(x, w, col, h, err)
                               : projection<false, Fast>(x, w, col, h, err);
            out += expand(bf16(sum));
        }
        if (!lane) store(p.y, HM_FP32, i, out, err);
    }
}

__global__ void moe_fast_quant(hm_moe p, unsigned *err) {
    unsigned i = blockIdx.x * 4 + threadIdx.x / 32;
    if (i < p.m * (p.k / 32))
        quant_group(expand(p.x[i * 32 + threadIdx.x % 32]), static_cast<Group *>(p.groups)[i], err);
}

// F5 (M<=8 persistent_fast): route_row and input quantization are data-independent.
// Block 0 computes exact top-6 routes; remaining blocks quantize p.x into p.groups.
template <unsigned MaxRows>
__global__ void moe_fast_route_and_quant(hm_moe p, const float *logits, const float *bias,
                                         unsigned *ids, float *routes, bool rounded,
                                         unsigned *err) {
    __shared__ float raw[MaxRows][512];
    if (blockIdx.x == 0) {
        unsigned r = threadIdx.x / 32;
        if (r < p.m)
            route_row<false>(logits, bias, ids, routes, nullptr, r, p.experts, raw[r], err,
                             rounded);
        return;
    }
    unsigned waves = blockDim.x / 32;
    unsigned i = (blockIdx.x - 1) * waves + threadIdx.x / 32;
    if (i < p.m * (p.k / 32))
        quant_group(expand(p.x[i * 32 + threadIdx.x % 32]), static_cast<Group *>(p.groups)[i], err);
}

constexpr unsigned lds_groups = 32768 / sizeof(Group);
constexpr unsigned moe_lds(unsigned groups) {
    return groups <= lds_groups ? groups * sizeof(Group) : 0;
}

// Copy contiguous words across lanes despite the 68-byte group stride.
// Larger vectors stay in global memory, with the same projection math.
template <bool Cache>
__device__ const Group *cache_groups(const Group *src, unsigned count) {
    extern __shared__ Group cached[];
    if constexpr (!Cache) return src;
    auto *dst = reinterpret_cast<unsigned char *>(cached);
    auto *in = reinterpret_cast<const unsigned char *>(src);
    for (unsigned i = threadIdx.x * 4; i < count * sizeof(Group); i += blockDim.x * 4)
        __builtin_memcpy(dst + i, in + i, 4);
    sync_lds();
    return cached;
}

template <bool Cache>
__global__ void moe_fast_w13_all(auto p, unsigned *err) {
    unsigned k = p.k / 32, h = p.hidden / 32, r = blockIdx.z;
    unsigned slot = blockIdx.y;
    const bool is_shared = slot == 6;
    unsigned id = is_shared ? p.experts : p.ids[r * 6 + slot];
    if (!is_shared && id >= p.experts) {
        reject(err, HM_INVALID_ARGUMENT);
        return;
    }
    auto *a = static_cast<Group *>(p.groups);
    __shared__ float tile[32];
    unsigned lane = threadIdx.x % 32, wave = threadIdx.x / 32;
    if (is_shared) {
        auto w = expert<true>(p, id);
        if (!valid_expert(w)) {
            if (!threadIdx.x) {
                reject(err, HM_INVALID_ARGUMENT);
                a[p.m * k + (r * 7 + slot) * h + blockIdx.x] = {};
            }
            return;
        }
        auto *input = cache_groups<Cache>(a + r * k, k);
        float value = hidden_value<true, true>(input, w, blockIdx.x * 32 + wave, k, 1.f, err);
        if (!lane) tile[wave] = value;
        sync_lds();
        if (!wave) quant_group(tile[lane], a[p.m * k + (r * 7 + slot) * h + blockIdx.x], err);
    } else {
        auto w = expert<false>(p, id);
        if constexpr (requires { p.routed; }) {
            if (!valid_expert(w)) {
                if (!threadIdx.x) {
                    reject(err, HM_INVALID_ARGUMENT);
                    a[p.m * k + (r * 7 + slot) * h + blockIdx.x] = {};
                }
                return;
            }
        }
        auto *input = cache_groups<Cache>(a + r * k, k);
        float route = p.routes[r * 6 + slot];
        float value = hidden_value<false, true>(input, w, blockIdx.x * 32 + wave, k, route, err);
        if (!lane) tile[wave] = value;
        sync_lds();
        if (!wave) quant_group(tile[lane], a[p.m * k + (r * 7 + slot) * h + blockIdx.x], err);
    }
}

template <bool Shared, bool Cache>
__global__ void moe_fast_w13(auto p, unsigned *err) {
    unsigned k = p.k / 32, h = p.hidden / 32, r = blockIdx.z;
    unsigned slot = Shared ? 6 : blockIdx.y;
    unsigned id = Shared ? p.experts : p.ids[r * 6 + slot];
    if (!Shared && id >= p.experts) {
        reject(err, HM_INVALID_ARGUMENT);
        return;
    }
    auto *a = static_cast<Group *>(p.groups);
    auto w = expert<Shared>(p, id);
    if constexpr (Shared || requires { p.routed; }) {
        if (!valid_expert(w)) {
            if (!threadIdx.x) {
                reject(err, HM_INVALID_ARGUMENT);
                a[p.m * k + (r * 7 + slot) * h + blockIdx.x] = {};
            }
            return;
        }
    }
    auto *input = cache_groups<Cache>(a + r * k, k);
    float route = Shared ? 1.f : p.routes[r * 6 + slot];
    __shared__ float tile[32];
    unsigned lane = threadIdx.x % 32, wave = threadIdx.x / 32;
    float value = hidden_value<Shared, true>(input, w, blockIdx.x * 32 + wave, k, route, err);
    if (!lane) tile[wave] = value;
    sync_lds();
    if (!wave) quant_group(tile[lane], a[p.m * k + (r * 7 + slot) * h + blockIdx.x], err);
}

// Decode a group once, then finish each row's four partial sums before
// loading another activation. This is the same dot2 tree as dot<...,false>.
template <bool EightBit, bench::Load Policy = bench::Load::nt>
__device__ __forceinline__ Group decode_group(const auto &w, unsigned col, unsigned blocks,
                                               unsigned b, unsigned *err) {
    size_t offset = (size_t(col) * blocks + b) * (EightBit ? 32 : 16);
    Group result;
    result.scale = factor<EightBit>(w, col, blocks, b, err);
    auto &weights = result.pairs;
    unsigned flags = 0;
#pragma unroll
    for (unsigned h = 0; h < (EightBit ? 2 : 1); h++) {
        auto words = weight_load<Policy, Words4>(w.data, offset + 16 * h);
#pragma unroll
        for (unsigned i = 0; i < 4; i++) {
            unsigned word = words[i];
            if constexpr (EightBit) {
                flags |= fp8_nan_flags(word);
                weights[h * 8 + 2 * i] = __builtin_bit_cast(Pair, fp8_fast_pair<false>(word));
                weights[h * 8 + 2 * i + 1] = __builtin_bit_cast(Pair, fp8_fast_pair<true>(word));
            } else {
                auto pairs = decode8(word);
#pragma unroll
                for (unsigned j = 0; j < 4; ++j)
                    weights[4 * i + j] = __builtin_bit_cast(Pair, pairs.v[j]);
            }
        }
    }
    if (flags & 0x80808080u) reject(err);
    return result;
}

__device__ __forceinline__ float group_product(const Group &x, const Group &w) {
    float part[4]{};
#pragma unroll
    for (unsigned j = 0; j < 16; j++)
        part[j % 4] = __builtin_amdgcn_fdot2(x.pairs[j], w.pairs[j], part[j % 4], false);
    return ((part[0] + part[1]) + (part[2] + part[3])) * x.scale * w.scale;
}

template <unsigned M, bool EightBit = true, bench::Load Policy = bench::Load::nt, unsigned Full = 0>
__device__ void shared_dot(float (&total)[M], const Group *a, unsigned stride, const auto &w,
                           unsigned col, unsigned blocks, unsigned b, unsigned *err,
                           unsigned rows = M) {
    auto weight = decode_group<EightBit, Policy>(w, col, blocks, b, err);
#pragma unroll
    for (unsigned r = 0; r < M; r++) {
        __builtin_amdgcn_sched_barrier(0);
        if (r >= Full && r >= rows) continue;
        total[r] += group_product(a[r * stride], weight);
    }
    __builtin_amdgcn_sched_barrier(0);
}

template <unsigned M, unsigned Capacity>
__device__ const Group *cache_rows(const Group *src, unsigned stride, unsigned start, unsigned count) {
    __shared__ Group cached[M * Capacity];
    if (start) sync_lds();
    constexpr unsigned row_bytes = Capacity * sizeof(Group);
    auto *dst = reinterpret_cast<unsigned char *>(cached);
    for (unsigned i = threadIdx.x * 4; i < M * row_bytes; i += blockDim.x * 4) {
        unsigned r = i / row_bytes, offset = i % row_bytes;
        auto *in = reinterpret_cast<const unsigned char *>(src + r * stride + start);
        if (offset < count * sizeof(Group)) __builtin_memcpy(dst + i, in + offset, 4);
    }
    sync_lds();
    return cached;
}

struct SharedProjection {
    const hm_expert *weight;
    const Group *input;
    Group *mid;
    float *partial;
    const unsigned *count;
    unsigned m, k, h;
};

// Residue zero owns even lanes and residue one owns odd lanes of the
// original wave. Each lane visits the same groups in the same order.
template <unsigned M, bench::Load Policy>
__global__ __launch_bounds__(256) void shared_partial(SharedProjection p, unsigned *err) {
    if (!*p.count) return;
    unsigned t = threadIdx.x, part = blockIdx.z, base = blockIdx.y * M;
    unsigned rows = min(M, p.m - base), blocks = p.k / 32;
    unsigned col = blockIdx.x * 16 + t / 16, lane = t % 16;
    constexpr unsigned pitch = M | 1, words = sizeof(Group) / 4;
    __shared__ Group cache[16 * pitch];
    float gate[M]{}, up[M]{};
    for (unsigned z = 0; z < blocks; z += 32) {
        if (z) sync_lds();
        for (unsigned i = t; i < rows * 16 * words; i += 256) {
            unsigned r = i / (16 * words), j = i / words % 16;
            unsigned b = z + shared_k_block(j, part);
            if (b >= blocks) continue;
            const Group *src = p.input + (base + r) * blocks + b;
            Group *dst = cache + j * pitch + r;
            unsigned offset = i % words * 4;
            __builtin_memcpy(reinterpret_cast<char *>(dst) + offset,
                             reinterpret_cast<const char *>(src) + offset, 4);
        }
        sync_lds();
        unsigned b = z + shared_k_block(lane, part);
        if (b < blocks) {
            shared_dot<M, true, Policy>(gate, cache + lane * pitch, 1, p.weight->w1,
                                         col, blocks, b, err, rows);
            shared_dot<M, true, Policy>(up, cache + lane * pitch, 1, p.weight->w3,
                                         col, blocks, b, err, rows);
        }
    }
#pragma unroll
    for (unsigned r = 0; r < M; ++r) {
        if (r >= rows) continue;
        float g = sum_wave<16>(gate[r]), u = sum_wave<16>(up[r]);
        if (!lane) {
            unsigned i = ((2 * part) * p.m + base + r) * p.h + col;
            p.partial[i] = g;
            p.partial[i + p.m * p.h] = u;
        }
    }
}

__global__ void shared_finish(SharedProjection p, unsigned *err) {
    if (!*p.count) return;
    unsigned i = 256 * blockIdx.x + threadIdx.x, size = p.m * p.h;
    if (i >= size) return;
    float g = p.partial[i] + p.partial[2 * size + i];
    float u = p.partial[size + i] + p.partial[3 * size + i];
    quant_group(finish_hidden(g, u, 1.f, err), p.mid[i / 32], err);
}

template <bench::Load Policy>
hm_status_t shared_split(hm_context c, SharedProjection p) {
    auto run = [&]<unsigned M>() {
        dim3 grid(p.h / 16, (p.m + M - 1) / M, 2);
        shared_partial<M, Policy><<<grid, 256, 0, stream(c)>>>(p, c.device_error);
    };
    if (p.m == 1)
        run.template operator()<1>();
    else if (p.m <= 4)
        run.template operator()<4>();
    else
        run.template operator()<8>();
    if (launched() != HM_OK) return HM_HIP_ERROR;
    shared_finish<<<(p.m * p.h + 255) / 256, 256, 0, stream(c)>>>(p, c.device_error);
    return launched();
}

template <unsigned M>
__global__ void moe_fast_w13_shared(hm_moe p, unsigned *err) {
    unsigned k = p.k / 32, h = p.hidden / 32;
    unsigned lane = threadIdx.x % 32, wave = threadIdx.x / 32, col = blockIdx.x * 32 + wave;
    auto *a = static_cast<Group *>(p.groups);
    auto w = p.expert[p.experts];
    if (!valid_expert(w)) return reject(err, HM_INVALID_ARGUMENT);
    float gate[M]{}, up[M]{};
    // Tile widths are multiples of the reduction width to preserve lane order.
    constexpr unsigned capacity = 2 * 32;
    for (unsigned start = 0; start < k; start += capacity) {
        unsigned count = min(k - start, capacity);
        auto *input = cache_rows<M, capacity>(a, k, start, count);
        for (unsigned i = lane; i < count; i += 32)
            shared_dot(gate, input + i, capacity, w.w1, col, k, start + i, err);
        for (unsigned i = lane; i < count; i += 32)
            shared_dot(up, input + i, capacity, w.w3, col, k, start + i, err);
    }
    __shared__ float tile[M][32];
#pragma unroll
    for (unsigned r = 0; r < M; r++) {
        float g = sum_wave(gate[r]), u = sum_wave(up[r]);
        if (!lane) tile[r][wave] = finish_hidden(g, u, 1.f, err);
    }
    sync_lds();
    if (wave < M)
        quant_group(tile[wave][lane], a[M * k + (wave * 7 + 6) * h + blockIdx.x], err);
}

template <bool Cache, bool IncludeShared>
__global__ void moe_fast_w2_routed(auto p, unsigned *err) {
    if constexpr (IncludeShared)
        if (!valid_expert(p.expert[p.experts])) return reject(err, HM_INVALID_ARGUMENT);
    unsigned r = blockIdx.y, h = p.hidden / 32;
    auto *ids = p.ids + r * 6;
    unsigned order = expert_order(ids, p.experts);
    if (order == UINT32_MAX) {
        // The following shared pass reads this partial sum even on invalid input.
        if constexpr (!IncludeShared) {
            unsigned col = (blockIdx.x * blockDim.x + threadIdx.x) / 8;
            if (col < p.k && !(threadIdx.x % 8)) p.y[r * p.k + col] = 0;
        }
        reject(err, HM_INVALID_ARGUMENT);
        return;
    }
    auto *a = static_cast<Group *>(p.groups);
    auto *mid = cache_groups<Cache>(a + p.m * (p.k / 32) + r * 7 * h, (IncludeShared ? 7 : 6) * h);
    unsigned col = (blockIdx.x * blockDim.x + threadIdx.x) / 8;
    if (col >= p.k) return;
    float out = 0;
    // Keep a single routed decode loop in the instruction cache.
#pragma unroll 1
    for (unsigned i = 0; i < 6; i++, order >>= 3) {
        unsigned slot = order & 7;
        auto w = expert(p, ids[slot]).w2;
        if constexpr (requires { p.routed; }) {
            if (!valid_u2(w)) {
                reject(err, HM_INVALID_ARGUMENT);
                if constexpr (!IncludeShared)
                    if (!(threadIdx.x % 8)) p.y[r * p.k + col] = 0;
                return;
            }
        }
        out += expand(bf16(projection<false, true>(mid + slot * h, w, col, h, err)));
    }
    if constexpr (IncludeShared) {
        auto shared = p.expert[p.experts].w2;
        out += expand(bf16(projection<true, true>(mid + 6 * h, shared, col, h, err)));
    }
    if (!(threadIdx.x % 8)) store(p.y, HM_FP32, r * p.k + col, out, err);
}

template <unsigned M>
__global__ void moe_fast_w2_shared(hm_moe p, unsigned *err) {
    if (!valid_expert(p.expert[p.experts])) return reject(err, HM_INVALID_ARGUMENT);
    unsigned h = p.hidden / 32;
    auto *mid = static_cast<const Group *>(p.groups) + M * (p.k / 32) + 6 * h;
    unsigned col = (blockIdx.x * blockDim.x + threadIdx.x) / 8;
    auto w = p.expert[p.experts].w2;
    float sum[M]{};
    constexpr unsigned capacity = 4 * 8;
    for (unsigned start = 0; start < h; start += capacity) {
        unsigned count = min(h - start, capacity);
        auto *input = cache_rows<M, capacity>(mid, 7 * h, start, count);
        if (col < p.k)
            for (unsigned i = threadIdx.x % 8; i < count; i += 8)
                shared_dot(sum, input + i, capacity, w, col, h, start + i, err);
    }
    if (col >= p.k) return;
#pragma unroll
    for (unsigned r = 0; r < M; r++) {
        sum[r] = sum_wave<8>(sum[r]);
        if (!(threadIdx.x % 8)) {
            unsigned i = r * p.k + col;
            store(p.y, HM_FP32, i, p.y[i] + expand(bf16(sum[r])), err);
        }
    }
}
} // namespace

hm_status_t hm_quantize_rows(hm_context c, const hm_bf16 *x, void *g, unsigned m, unsigned k) {
    if (!valid(c) || !aligned(x, 2) || !aligned(g) || !m || m > 6 || !k || k % 32)
        return HM_INVALID_ARGUMENT;
    unsigned count = m * (k / 32);
    quant_rows<<<(count + 3) / 4, 128, 0, stream(c)>>>(x, static_cast<unsigned *>(g), count,
                                                       c.device_error);
    return launched();
}
hm_status_t hm_mxfp4_rows(hm_context c, const void *g, hm_weights w, hm_scales2 s, float *y,
                          unsigned m, unsigned n, unsigned k) {
    if (bool(s.pages) != bool(s.exceptions) || bool(s.pages) != bool(s.values))
        return HM_INVALID_ARGUMENT;
    if (!valid(c) || !aligned(g) || !aligned(w.data) || !aligned(y, 4) || !m || m > 6 || !k ||
        k % 32 || !n || n > INT32_MAX || bool(w.scales) == bool(s.codes) ||
        (s.codes && !aligned(s.codes, 4)) ||
        (s.pages && (!aligned(s.pages, 4) || !aligned(s.exceptions, 4) || !s.values)))
        return HM_INVALID_ARGUMENT;
    auto run = [&]<unsigned M>() {
        auto a = static_cast<const unsigned *>(g);
        if (s.codes)
            rows<M, true>
                <<<(n + 3) / 4, 128, 0, stream(c)>>>(a, w, s, y, n, k / 32, c.device_error);
        else
            rows<M, false>
                <<<(n + 3) / 4, 128, 0, stream(c)>>>(a, w, s, y, n, k / 32, c.device_error);
    };
    switch (m) {
    case 1:
        run.operator()<1>();
        break;
    case 2:
        run.operator()<2>();
        break;
    case 3:
        run.operator()<3>();
        break;
    case 4:
        run.operator()<4>();
        break;
    case 5:
        run.operator()<5>();
        break;
    case 6:
        run.operator()<6>();
        break;
    }
    return launched();
}
template <bool Fast>
static hm_status_t launch_moe(hm_context c, auto p, unsigned blocks,
                              const float *logits = nullptr, const float *bias = nullptr,
                              unsigned *ids = nullptr, float *routes = nullptr,
                              bool rounded = false) {
    if (tier1_fusions_gate() == Tier1Gate::Invalid) return HM_INVALID_ARGUMENT;
    if (!valid(c) || !aligned(p.x, 2) || !aligned(p.expert, alignof(hm_expert)) ||
        !aligned(p.ids, 4) || !aligned(p.routes, 4) || !aligned(p.y, 4) || !aligned(p.groups) ||
        !p.m || p.m > 16 || p.experts < 6 || p.experts > 512 || !p.k || p.k % 32 || !p.hidden ||
        p.hidden % 32 || p.k > 65536 || p.hidden > 65536 || !p.poll_limit || !blocks ||
        blocks > 65535)
        return HM_INVALID_ARGUMENT;
    if constexpr (Fast) {
        unsigned k = p.k / 32, h = p.hidden / 32;
        if (logits) {
            if (p.m == 1) {
                moe_fast_route_and_quant<1>
                    <<<1 + (k + 3) / 4, 128, 0, stream(c)>>>(p, logits, bias, ids, routes, rounded,
                                                             c.device_error);
            } else {
                unsigned threads = p.m <= 4 ? 128 : 256;
                unsigned waves = threads / 32;
                unsigned quant_blocks = (p.m * k + waves - 1) / waves;
                if (p.m <= 4)
                    moe_fast_route_and_quant<4>
                        <<<1 + quant_blocks, 128, 0, stream(c)>>>(p, logits, bias, ids, routes,
                                                                  rounded, c.device_error);
                else
                    moe_fast_route_and_quant<8>
                        <<<1 + quant_blocks, 256, 0, stream(c)>>>(p, logits, bias, ids, routes,
                                                                  rounded, c.device_error);
            }
        } else {
            moe_fast_quant<<<(p.m * k + 3) / 4, 128, 0, stream(c)>>>(p, c.device_error);
        }
        if (launched() != HM_OK) return HM_HIP_ERROR;
        dim3 grid((p.k + 63) / 64, p.m);
        bool reuse_shared = p.m >= 2 && p.m <= 8;
        auto w13 = [&]<bool Cache>() {
            if (!reuse_shared) {
                moe_fast_w13_all<Cache>
                    <<<dim3(h, 7, p.m), 1024, moe_lds(k), stream(c)>>>(p, c.device_error);
                return launched();
            }
            moe_fast_w13<false, Cache>
                <<<dim3(h, 6, p.m), 1024, moe_lds(k), stream(c)>>>(p, c.device_error);
            return launched();
        };
        auto status = moe_lds(k) ? w13.template operator()<true>() : w13.template operator()<false>();
        if (status != HM_OK) return status;
        auto w2 = [&]<bool IncludeShared>() {
            unsigned bytes = moe_lds((IncludeShared ? 7 : 6) * h);
            if (bytes)
                moe_fast_w2_routed<true, IncludeShared>
                    <<<grid, 512, bytes, stream(c)>>>(p, c.device_error);
            else
                moe_fast_w2_routed<false, IncludeShared>
                    <<<grid, 512, 0, stream(c)>>>(p, c.device_error);
            return launched();
        };
        if (!reuse_shared) return w2.template operator()<true>();
        return dispatch_rows(p.m, [&]<unsigned M>() {
            moe_fast_w13_shared<M><<<h, 1024, 0, stream(c)>>>(p, c.device_error);
            if (launched() != HM_OK) return HM_HIP_ERROR;
            if (w2.template operator()<false>() != HM_OK) return HM_HIP_ERROR;
            moe_fast_w2_shared<M><<<grid.x, 512, 0, stream(c)>>>(p, c.device_error);
            return launched();
        });
    }
    void *args[] = {&p, &c.device_error};
    return hipLaunchCooperativeKernel(reinterpret_cast<const void *>(persistent<false>), dim3(blocks),
                                      dim3(128), args, 0, stream(c)) == hipSuccess
               ? HM_OK
               : HM_HIP_ERROR;
}
hm_status_t hm_moe_persistent(hm_context c, hm_moe p, unsigned blocks) {
    return launch_moe<false>(c, p, blocks);
}
hm_status_t hm_moe_persistent_fast(hm_context c, hm_moe p, unsigned blocks) {
    return launch_moe<true>(c, p, blocks);
}
hm_status_t hm_moe_persistent_fast_u2(hm_context c, hm_moe_u2 p, unsigned blocks) {
    if (!aligned(p.routed, alignof(hm_expert_u2))) return HM_INVALID_ARGUMENT;
    return launch_moe<true>(c, U2<hm_moe>{p.base, p.routed}, blocks);
}
hm_status_t hm_moe_persistent_fast_route(hm_context c, const float *logits, const float *bias,
                                         unsigned *ids, float *routes, hm_moe p, unsigned blocks,
                                         int round_bf16) {
    if (!HM_TIER1_EAGER_FUSIONS || !p.m || p.m > 8 || !aligned(logits, 4) || !aligned(bias, 4) ||
        (round_bf16 != 0 && round_bf16 != 1))
        return HM_INVALID_ARGUMENT;
    p.ids = ids;
    p.routes = routes;
    return launch_moe<true>(c, p, blocks, logits, bias, ids, routes, round_bf16 != 0);
}
hm_status_t hm_moe_persistent_fast_route_u2(hm_context c, const float *logits, const float *bias,
                                            unsigned *ids, float *routes, hm_moe_u2 p,
                                            unsigned blocks, int round_bf16) {
    if (!HM_TIER1_EAGER_FUSIONS || !p.base.m || p.base.m > 8 || !aligned(logits, 4) ||
        !aligned(bias, 4) || !aligned(p.routed, alignof(hm_expert_u2)) ||
        (round_bf16 != 0 && round_bf16 != 1))
        return HM_INVALID_ARGUMENT;
    p.base.ids = ids;
    p.base.routes = routes;
    return launch_moe<true>(c, U2<hm_moe>{p.base, p.routed}, blocks, logits, bias, ids, routes,
                            round_bf16 != 0);
}

size_t hm_moe_grouped_scratch_bytes(unsigned m, unsigned k, unsigned h, unsigned experts) {
    if (!m || m > 65535 || !k || k % 32 || k > 65536 || !h || h % 32 || h > 65536 ||
        experts < 6 || experts > 512)
        return 0;
    return size_t(m) * (2 * (6 * k + 7 * h) + 4 * (7 * (h / 32) + 7)) + sizeof(unsigned) +
           hm::tile_capacity(m, experts) * sizeof(hm::ExpertTile);
}

namespace {
// One block validates the CSR before following any indirect pointer. A
// duplicate slot necessarily leaves a missing slot, caught by expert_order.
__global__ void grouped_schedule(auto p, unsigned *err) {
    GroupedScratch s(p);
    unsigned t = threadIdx.x;
    __shared__ unsigned bad, wave_count[16];
    if (!t) bad = 0;
    for (unsigned j = t; j < 6 * p.m; j += 512) s.ids[j] = UINT32_MAX;
    __syncthreads();
    for (unsigned e = t; e <= p.experts; e += 512) {
        bool valid = e == p.experts ? valid_expert(p.expert[e]) : valid_expert(expert(p, e));
        if (!valid ||
            (e < p.experts && !valid_span(e, p.offsets[e], p.offsets[e + 1], p.m, p.experts)))
            atomicOr(&bad, 1u);
    }
    sync_lds();
    // Prefix the tile counts in expert order. An invalid span must never
    // participate in the scan or reach an indirect load.
    bool active = !bad && t < p.experts;
    unsigned begin = active ? p.offsets[t] : 0, end = active ? p.offsets[t + 1] : 0;
    unsigned rows = expert_rows(p.m, p.experts);
    unsigned number = (end - begin + rows - 1) / rows;
    unsigned incl = scan_wave<false>(number, t % 32);
    if (t % 32 == 31) wave_count[t / 32] = incl;
    sync_lds();
    unsigned at = incl - number;
    for (unsigned w = 0; w < t / 32; ++w) at += wave_count[w];
    for (unsigned pos = begin; pos < end; pos += rows)
        s.tiles[at++] = expert_tile(t, pos, end, rows);
    for (unsigned pos = begin; pos < end; ++pos) {
        unsigned j = p.jobs[pos];
        if (j < p.m * 6) atomicExch(s.ids + j, t);
    }
    __syncthreads();
    for (unsigned r = t; r < p.m; r += 512) {
        unsigned order = expert_order(s.ids + r * 6, p.experts);
        if (order == UINT32_MAX) atomicOr(&bad, 1u);
        s.order[r] = order;
    }
    __syncthreads();
    if (t == 511) {
        *s.cursor(true) = *s.cursor(false) = 0;
        *s.count = bad ? 0 : at;
        if (bad) reject(err, HM_INVALID_ARGUMENT);
    }
}

__global__ void grouped_quant(hm_moe_grouped p, unsigned *err) {
    GroupedScratch s(p);
    size_t i = size_t(blockIdx.x) * 256 + threadIdx.x;
    if (i >= size_t(p.m) * p.k) return;
    float x = expand(p.x[i]);
    if (!valid_grouped_input(x, i < 6 * p.m ? p.routes[i] : 1.f)) reject(err);
    float scale = activation_scale(fmaxf(maximum<32>(fabsf(x)), 1.e-4f));
    s.out[i] = round_e4m3(x * inverse_activation_scale(scale));
    // Both scale planes fit behind x in the six routed output slots.
    // Scaling on load serializes the four independent panel reads.
    if (!(i % 32)) {
        size_t elements = size_t(p.m) * p.k;
        auto *scales = reinterpret_cast<float *>(s.out + elements);
        scales[i / 32] = mx_group_scale(scale);
        scales[elements / 32 + i / 32] = scale;
    }
}

using bench::Panel;

// Reuse both halves and the eight row scales for every W1/W3 column
// owned by the wave. Keep the K32 and FP32 accumulation order fixed.
template <bool Shared, class W>
__device__ __forceinline__ void grouped_dot(Acc &total, Fragment lo, Fragment hi, Acc sx,
                                             const W &w, unsigned c, unsigned slot) {
    Acc part = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(lo, w.data.get(c, 0), Acc{});
    part = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(hi, w.data.get(c, 1), part);
    float sw = w.scale[W::scale_row(c, slot)];
    if constexpr (!Shared) {
#pragma unroll
        for (unsigned i = 0; i < 8; ++i) part[i] = __builtin_rintf(part[i]);
    }
    Acc scaled;
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) scaled[i] = part[i] * sx[i];
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) total[i] = fmaf(scaled[i], sw, total[i]);
}

template <unsigned Rows, Panel Layout>
constexpr unsigned grouped_threads = Rows <= 32 && Layout != Panel::padded ? 128 : 256;

template <bool First, bool Shared, unsigned Rows, Panel Layout>
constexpr unsigned grouped_bn = !First && Layout == Panel::padded && Rows <= 32 ? 128 : 64;

template <bool First, bool Shared, unsigned Rows, Panel Layout>
__device__ __forceinline__ void grouped_tile(const auto &p, unsigned *err, unsigned index,
                                            unsigned start) {
    GroupedScratch s(p);
    ExpertTile tile = Shared ? ExpertTile{p.experts, Rows * index, min(Rows, p.m - Rows * index)}
                             : s.tiles[index];
    auto w = expert<Shared>(p, tile.id);
    unsigned t = threadIdx.x;
    // Recompute lane addresses per tile so they do not stay live for
    // the entire queue. This is a compiler constraint, no ISA is issued.
    if constexpr (!Shared && Layout != Panel::padded) asm volatile("" : "+v"(t));
    unsigned lane = t % 16, half = t / 16 % 2, wave = t / 32;
    constexpr unsigned bn = grouped_bn<First, Shared, Rows, Layout>;
    constexpr bool wide_n = bn == 128;
    constexpr bool narrow = Rows == 16 && Layout != Panel::padded;
    constexpr bool split_first = First && !Shared && Layout == Panel::padded && Rows <= 32;
    constexpr unsigned columns =
        wide_n ? (Rows / 16) : ((narrow || split_first) ? 1 : 2);
    unsigned row = t / 4, strip = t % 4;
    const bool active_wave = !(split_first && Rows == 16 && wave >= 4);
    unsigned base = narrow ? 0
                  : split_first ? (Rows == 16 ? 0 : (wave / 4) * 16)
                  : wide_n ? (Rows == 16 ? 0 : Rows == 32 ? (wave / 4) * 16 : (wave / 2) * 16)
                  : (wave / 2) * 16;
    unsigned bc = narrow ? wave * 16
                : split_first ? (Rows == 16 ? wave * 16 : (wave % 4) * 16)
                : wide_n ? (Rows == 16 ? wave * 16 : Rows == 32 ? (wave % 4) * 32 : (wave % 2) * 64)
                : (wave % 2) * 32;
    unsigned col = start + bc;
    unsigned n = First ? p.hidden : p.k;
    unsigned blocks = (First ? p.k : p.hidden) / 32;
    const auto *input = First ? s.out : s.mid;
    const auto *scales = First ? reinterpret_cast<float *>(s.out + size_t(p.m) * p.k) : s.mid_scale;
    if constexpr (First && Shared) scales += size_t(p.m) * p.k / 32;
    size_t src = tile.begin + row;
    if constexpr (First && !Shared) {
        if (row < tile.rows) src = p.jobs[src] / 6;
    } else if constexpr (!First && Shared)
        src += 6 * p.m;
    constexpr unsigned projections = First ? 2 : 1;
    constexpr unsigned loaders = !Shared && Layout == Panel::compact_bk64 ? 2 : 4;
    constexpr unsigned depth = WeightPanel<Shared, loaders>::depth;
    constexpr unsigned workers = grouped_threads<Rows, Layout>;
    constexpr unsigned loads = (bn * loaders + workers - 1) / workers;
    unsigned weight_row = t / loaders;
    struct ActTile {
        BfTile<Rows> data;
        float scale[2][Rows / 2];
        unsigned padding[Layout == Panel::padded ? 8 : 1];
    };
    using A = ActTile;
    using W = std::conditional_t<Layout == Panel::padded, Tile<bn>, CompactTile<bn, loaders>>;
    __shared__ A a[depth];
    __shared__ W weights[projections][depth];
    Acc result[projections][columns]{};
    WeightLoad next_w[projections][loads];
    auto fetch_panel = [&](unsigned z) {
        if constexpr (workers > bn * loaders)
            if (t >= bn * loaders) return;
#pragma unroll
        for (unsigned q = 0; q < projections; ++q) {
            auto matrix = q ? w.w3 : (First ? w.w1 : w.w2);
#pragma unroll
            for (unsigned i = 0; i < loads; ++i)
                next_w[q][i] = fetch_weight<Shared, loaders>(
                    matrix, start + weight_row + i * (workers / loaders), n, blocks, z);
        }
    };
    fetch_panel(0);
    for (unsigned z = 0; z < blocks; z += depth) {
        // Issue activation loads while finishing the previous tile, then
        // decode the prefetched weights before consuming the activations.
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
#pragma unroll
        for (unsigned q = 0; q < projections; ++q) {
            if (workers <= bn * loaders || t < bn * loaders) {
#pragma unroll
                for (unsigned i = 0; i < loads; ++i) {
                    unsigned c = weight_row + i * (workers / loaders);
                    auto v = next_w[q][i];
                    if constexpr (requires { w.w1.scales.codes; }) {
                        auto &matrix = q ? w.w3 : (First ? w.w1 : w.w2);
                        unsigned b = z + WeightPanel<false, loaders>(t).block;
                        size_t index = size_t(start + c) * blocks + b;
                        if (start + c < n && b < blocks)
                            v.code = unpack_scale2(matrix.scales, index, v.code);
                    }
                    stage_weight<Shared, !Shared>(weights[q], c, v, err);
                }
            }
            __builtin_amdgcn_sched_barrier(0);
        }
        if (row < Rows) {
#pragma unroll
            for (unsigned b = 0; b < depth; ++b) {
                a[b].data.put_strip(row, strip, next_x[b]);
                if (!strip) a[b].scale[row & 1][row >> 1] = next_scale[b];
            }
        }
        sync_lds();
        if (z + depth < blocks) fetch_panel(z + depth);
        if (!active_wave || base >= tile.rows || col >= n) continue;
#pragma unroll
        for (unsigned b = 0; b < depth; ++b) {
            if (z + b >= blocks) break;
            auto lo = a[b].data.get(base + lane, 0);
            auto hi = a[b].data.get(base + lane, 1);
            const float *sp = &a[b].scale[half][base >> 1];
            float4 s_lo = load<float4>(sp), s_hi = load<float4>(sp + 4);
            Acc sx{s_lo.x, s_lo.y, s_lo.z, s_lo.w, s_hi.x, s_hi.y, s_hi.z, s_hi.w};
            if constexpr (columns == 2) {
#pragma unroll
                for (unsigned q = 0; q < projections; ++q) {
                    unsigned c0 = bc + lane, c1 = bc + 16 + lane;
                    Acc p0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                        lo, weights[q][b].data.get(c0, 0), Acc{});
                    p0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                        hi, weights[q][b].data.get(c0, 1), p0);
                    Acc p1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                        lo, weights[q][b].data.get(c1, 0), Acc{});
                    p1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                        hi, weights[q][b].data.get(c1, 1), p1);
                    float sw0 = weights[q][b].scale[W::scale_row(c0, b)];
                    float sw1 = weights[q][b].scale[W::scale_row(c1, b)];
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
                        result[q][0][i] = fmaf(s0[i], sw0, result[q][0][i]);
                        result[q][1][i] = fmaf(s1[i], sw1, result[q][1][i]);
                    }
                }
            } else {
#pragma unroll
                for (unsigned q = 0; q < projections; ++q)
#pragma unroll
                    for (unsigned j = 0; j < columns; ++j) {
                        if constexpr (wide_n && columns == 4)
                            if (j == 2) __builtin_amdgcn_sched_barrier(0);
                        grouped_dot<Shared>(result[q][j], lo, hi, sx, weights[q][b],
                                            bc + 16 * j + lane, b);
                    }
            }
        }
    }
    if constexpr (narrow || split_first) {
        // Adjacent waves own 16 columns each and agree on one activation
        // scale per 32 columns, even on a short final tile.
        __shared__ float peaks[workers / 32][16];
        Acc mid{};
        if (active_wave) {
#pragma unroll
            for (unsigned d = 0; d < 8; ++d) {
                unsigned r_local = 2 * d + half;
                unsigned r = base + r_local;
                if (r >= tile.rows || col >= n) continue;
                unsigned job = p.jobs[tile.begin + r];
                if constexpr (First) {
                    mid[d] = finish_hidden(result[0][0][d], result[1][0][d], p.routes[job], err);
                    if (!isfinite(mid[d])) reject(err);
                    float high = maximum<16>(fabsf(mid[d]));
                    if (!lane) peaks[wave][r_local] = high;
                } else
                    store(s.out, HM_BF16, size_t(job) * n + col + lane, result[0][0][d], err);
            }
        }
        if constexpr (First) {
            sync_lds();
            if (active_wave) {
#pragma unroll
                for (unsigned d = 0; d < 8; ++d) {
                    unsigned r_local = 2 * d + half;
                    unsigned r = base + r_local;
                    if (r >= tile.rows || col >= n) continue;
                    float peak = fmaxf(peaks[wave][r_local], peaks[wave ^ 1][r_local]);
                    float sc = activation_scale(fmaxf(peak, 1.e-4f));
                    size_t i = size_t(tile.begin + r) * n + col;
                    if (!(wave % 2) && !lane) s.mid_scale[i / 32] = mx_group_scale(sc);
                    s.mid[i + lane] = round_e4m3(mid[d] * inverse_activation_scale(sc));
                }
            }
        }
        return;
    }
    if (col >= n) return;
#pragma unroll
    for (unsigned d = 0; d < 8; ++d) {
        unsigned r = base + 2 * d + half;
        __builtin_amdgcn_sched_barrier(0);
        if (r >= tile.rows) continue;
        unsigned pos = tile.begin + r;
        if constexpr (First) {
            float route = Shared ? 1.f : p.routes[p.jobs[pos]];
            float lo = finish_hidden(result[0][0][d], result[1][0][d], route, err);
            float hi = finish_hidden(result[0][1][d], result[1][1][d], route, err);
            if (!isfinite(lo) || !isfinite(hi)) reject(err);
            float peak = maximum<16>(fmaxf(fabsf(lo), fabsf(hi)));
            float sc = activation_scale(fmaxf(peak, 1.e-4f));
            size_t i = size_t(pos + (Shared ? 6 * p.m : 0)) * p.hidden + col;
            if (!lane) s.mid_scale[i / 32] = Shared ? sc : mx_group_scale(sc);
            s.mid[i + lane] = round_e4m3(lo * inverse_activation_scale(sc));
            s.mid[i + lane + 16] = round_e4m3(hi * inverse_activation_scale(sc));
        } else if constexpr (Shared) {
            size_t i = size_t(pos) * p.k + col + lane;
            unsigned order = s.order[pos];
#pragma unroll
            for (unsigned j = 0; j < columns; ++j) {
                if (col + 16 * j + lane >= n) continue;
                float sum = 0;
#pragma unroll
                for (unsigned e = 0; e < 6; ++e) {
                    size_t src_i =
                        size_t(6 * pos + ((order >> (3 * e)) & 7)) * p.k + col + 16 * j + lane;
                    sum += expand(s.out[src_i]);
                }
                float v = expand(bf16(result[0][j][d]));
                if (!isfinite(v)) reject(err);
                store(p.y, HM_FP32, i + 16 * j, sum + v, err);
            }
        } else {
            size_t row_base = size_t(p.jobs[pos]) * p.k + col + lane;
#pragma unroll
            for (unsigned j = 0; j < columns; ++j)
                if (col + 16 * j + lane < n)
                    store(s.out, HM_BF16, row_base + 16 * j, result[0][j][d], err);
        }
    }
}
template <bool First, bool Shared, unsigned Rows, Panel Layout>
__global__ __launch_bounds__((grouped_threads<Rows, Layout>))
void grouped_project(auto p, unsigned *err) {
    GroupedScratch s(p);
    unsigned count = *s.count;
    if (!count) return;
    constexpr unsigned bn = grouped_bn<First, Shared, Rows, Layout>;
    if constexpr (Shared || Layout == Panel::padded) {
        if (Shared || blockIdx.y < count)
            grouped_tile<First, Shared, Rows, Layout>(p, err, blockIdx.y, bn * blockIdx.x);
    } else {
        // One reservation per whole CTA, including the column index.
        // Publishing the reservation also protects reuse of the LDS panel.
        __shared__ unsigned next;
        unsigned cols = ((First ? p.hidden : p.k) + bn - 1) / bn;
        for (unsigned task = blockIdx.x; task < count * cols; task = next) {
            auto item = grouped_task(task, cols);
            grouped_tile<First, false, Rows, Layout>(p, err, item.row, bn * item.col);
            if (!threadIdx.x) next = gridDim.x + atomicAdd(s.cursor(First), 1u);
            sync_lds();
        }
    }
}
} // namespace

static hm_status_t launch_grouped(hm_context c, auto p, Panel gate, Panel down) {
    size_t bytes = hm_moe_grouped_scratch_bytes(p.m, p.k, p.hidden, p.experts);
    if (!bytes || p.scratch_bytes < bytes || !valid(c) || !aligned(p.x) || !aligned(p.scratch) ||
        !aligned(p.expert, alignof(hm_expert)) || !aligned(p.offsets, 4) || !aligned(p.jobs, 4) ||
        !aligned(p.routes, 4) || !aligned(p.y, 4))
        return HM_INVALID_ARGUMENT;
    grouped_schedule<<<1, 512, 0, stream(c)>>>(p, c.device_error);
    if (launched() != HM_OK) return HM_HIP_ERROR;
    grouped_quant<<<(size_t(p.m) * p.k + 255) / 256, 256, 0, stream(c)>>>(p, c.device_error);
    if (launched() != HM_OK) return HM_HIP_ERROR;
    auto run = [&]<bool First, bool Shared>() {
        auto project = [&]<unsigned Rows, Panel Layout>() {
            constexpr unsigned bn = grouped_bn<First, Shared, Rows, Layout>;
            unsigned cols = ((First ? p.hidden : p.k) + bn - 1) / bn;
            constexpr unsigned threads = grouped_threads<Rows, Layout>;
            dim3 grid(cols, Shared ? (p.m + Rows - 1) / Rows : tile_limit(p.m, p.experts));
            if constexpr (!Shared && Layout != Panel::padded) {
                constexpr unsigned per_wgp = Rows == 64 ? 5 : First ? 6 : 10;
                grid = dim3(grouped_blocks(p.m, Rows, cols, HM_TARGET_WGPS * per_wgp));
            }
            if constexpr (Shared)
                grouped_project<First, true, Rows, Layout>
                    <<<grid, threads, 0, stream(c)>>>(static_cast<hm_moe_grouped>(p), c.device_error);
            else
                grouped_project<First, false, Rows, Layout>
                    <<<grid, threads, 0, stream(c)>>>(p, c.device_error);
        };
        auto launch = [&]<unsigned Rows>() {
            auto mode = First ? gate : down;
            if constexpr (!Shared && requires { p.routed; })
                project.template operator()<Rows, Panel::padded>();
            else if (mode == Panel::padded)
                project.template operator()<Rows, Panel::padded>();
            else if constexpr (Shared)
                project.template operator()<Rows, Panel::compact_bk128>();
            else if (mode == Panel::compact_bk64)
                project.template operator()<Rows, Panel::compact_bk64>();
            else
                project.template operator()<Rows, Panel::compact_bk128>();
        };
        if constexpr (Shared) {
            launch.template operator()<64>();
        } else {
            unsigned rows = expert_rows(p.m, p.experts);
            if (rows == 16)
                launch.template operator()<16>();
            else if (rows == 32)
                launch.template operator()<32>();
            else
                launch.template operator()<64>();
        }
        return launched();
    };
    if (run.template operator()<true, false>() != HM_OK ||
        run.template operator()<true, true>() != HM_OK ||
        run.template operator()<false, false>() != HM_OK)
        return HM_HIP_ERROR;
    return run.template operator()<false, true>();
}

hm_status_t hm::bench::grouped(hm_context c, hm_moe_grouped p, Panel gate, Panel down) {
    return launch_grouped(c, p, gate, down);
}
hm_status_t hm_moe_grouped_prefill(hm_context c, hm_moe_grouped p) {
    return launch_grouped(c, p, Panel::padded, Panel::padded);
}
hm_status_t hm_moe_grouped_prefill_u2(hm_context c, hm_moe_grouped_u2 p) {
    if (!aligned(p.routed, alignof(hm_expert_u2))) return HM_INVALID_ARGUMENT;
    return launch_grouped(c, U2<hm_moe_grouped>{p.base, p.routed}, Panel::padded, Panel::padded);
}

namespace {
// Mid slots 0..m-1 belong to the shared expert. Native BF16 shared
// activations fit in the same storage as the 68-byte quantized groups.
template <unsigned Rows> struct DecodeScratch {
    DecodeSchedule<Rows> *schedule;
    hm_bf16 *partial;
    Group *mid, *input;

    __host__ __device__ explicit DecodeScratch(hm_moe_dedup p) {
        unsigned jobs = p.m * (p.topk + 1);
        schedule = static_cast<DecodeSchedule<Rows> *>(p.scratch);
        partial = reinterpret_cast<hm_bf16 *>(schedule + 1);
        mid = reinterpret_cast<Group *>(partial + jobs * p.k);
        input = mid + jobs * (p.hidden / 32);
    }
};

template <unsigned Rows, bool Split, unsigned Short = 3>
__device__ __forceinline__ void build_schedule(const auto &p, const unsigned *ids,
                                                 const float *routes, unsigned *err) {
    DecodeScratch<Rows> s(p);
    __shared__ unsigned bad, count, heavy;
    unsigned t = threadIdx.x, slots = p.m * p.topk;
    if (!t) {
        bad = count = 0;
        if constexpr (Split) heavy = 0;
    }
    sync_lds();
    if (t < p.m) {
        unsigned order = expert_order(ids + t * p.topk, p.experts, p.topk);
        if (order == UINT32_MAX) atomicOr(&bad, 1u);
        s.schedule->order[t] = order;
    }
    if (t < slots && !isfinite(routes[t])) atomicOr(&bad, 2u);
    sync_lds();
    bool valid_ids = !bad;
    sync_lds();
    if (valid_ids) {
        bool active = t < slots;
        uint64_t mask = 0;
        if constexpr (Short < 3) {
            static_assert(Rows == 16 && Split);
            if (active) {
                mask = job_mask(ids, slots, t);
                active = unsigned(__builtin_ctzll(mask)) == t; // includes t itself
            }
        } else
            active = active && first_job(ids, t);
        if (active) {
            // Grow the two queues from opposite ends. Every expert has
            // at least one distinct job, so their combined size fits.
            bool large = Short < 3 ? unsigned(__builtin_popcountll(mask)) > Short
                                   : Split && long_list(ids, slots, t);
            unsigned i = large ? 8 * Rows - 1 - atomicAdd(&heavy, 1u) : atomicAdd(&count, 1u);
            if constexpr (Short < 3)
                collect_mask(s.schedule->active[i], ids[t], mask);
            else
                collect_jobs(s.schedule->active[i], ids, slots, t);
        }
        // A full 64 x 8 batch uses every thread, including the shared validator.
        if (active && !valid_expert(expert(p, ids[t]))) atomicOr(&bad, 1u);
        if (!t && !p.shared_w1_bf16 && !valid_expert(p.expert[p.experts])) atomicOr(&bad, 1u);
    }
    sync_lds();
    if (!t) {
        s.schedule->count = bad ? 0 : count + (Split ? heavy : 0);
        s.schedule->long_count = Split && !bad ? heavy : 0;
        if (bad) reject(err, bad & 1 ? HM_INVALID_ARGUMENT : HM_NONFINITE);
    }
}

template <unsigned Rows, bool Split>
__global__ void dedup_schedule(auto p, unsigned *err) {
    __shared__ unsigned ids[8 * Rows];
    unsigned t = threadIdx.x;
    if (t < p.m * p.topk) ids[t] = p.ids[t];
    build_schedule<Rows, Split>(p, ids, p.routes, err);
}

template <unsigned Short>
__global__ void small_schedule(auto p, unsigned *err) {
    __shared__ unsigned ids[8 * 6];
    unsigned t = threadIdx.x;
    if (t < p.m * 6) ids[t] = p.ids[t];
    build_schedule<16, true, Short>(p, ids, p.routes, err);
}

template <bool Split = false, unsigned Short = 3>
__global__ void route_schedule(auto p, const float *logits, const float *bias,
                               unsigned *ids, float *routes, bool rounded, unsigned *err) {
    unsigned t = threadIdx.x, r = t / 32;
    __shared__ float raw[8][512], weights[16 * 6];
    __shared__ unsigned selected[16 * 6];
    for (unsigned row = r; row < p.m; row += 8)
        route_row<false>(logits, bias, selected, weights, nullptr, row, p.experts, raw[r], err,
                         rounded);
    // The schedule's first LDS barrier publishes all active waves' routes.
    // Write the caller's outputs once, without reading them back here.
    build_schedule<16, Split, Short>(p, selected, weights, err);
    if (t < 6 * p.m) {
        ids[t] = selected[t];
        routes[t] = weights[t];
    }
}

template <unsigned Rows>
__global__ void dedup_quant(hm_moe_dedup p, unsigned *err) {
    unsigned i = blockIdx.x * 4 + threadIdx.x / 32;
    if (i < p.m * (p.k / 32))
        quant_group(expand(p.x[i * 32 + threadIdx.x % 32]), DecodeScratch<Rows>(p).input[i], err);
}

// F5 (dedup opt-in): schedule build and input quantization are data-independent.
template <unsigned Rows, bool Split, unsigned Short = 3>
__global__ void dedup_schedule_and_quant(auto p, unsigned *err) {
    if (blockIdx.x == 0) {
        __shared__ unsigned ids[8 * Rows];
        unsigned t = threadIdx.x;
        if (t < p.m * p.topk) ids[t] = p.ids[t];
        build_schedule<Rows, Split, Short>(p, ids, p.routes, err);
        return;
    }
    unsigned waves = blockDim.x / 32;
    unsigned i = (blockIdx.x - 1) * waves + threadIdx.x / 32;
    if (i < p.m * (p.k / 32))
        quant_group(expand(p.x[i * 32 + threadIdx.x % 32]), DecodeScratch<Rows>(p).input[i], err);
}

// F5 (route + schedule + quant opt-in, raw & U2).
template <bool Split = false, unsigned Short = 3>
__global__ void route_schedule_and_quant(auto p, const float *logits, const float *bias,
                                         unsigned *ids, float *routes, bool rounded,
                                         unsigned *err) {
    __shared__ float raw[8][512], weights[16 * 6];
    __shared__ unsigned selected[16 * 6];
    if (blockIdx.x == 0) {
        unsigned t = threadIdx.x, r = t / 32;
        for (unsigned row = r; row < p.m; row += 8)
            route_row<false>(logits, bias, selected, weights, nullptr, row, p.experts, raw[r], err,
                             rounded);
        build_schedule<16, Split, Short>(p, selected, weights, err);
        if (t < 6 * p.m) {
            ids[t] = selected[t];
            routes[t] = weights[t];
        }
        return;
    }
    unsigned i = (blockIdx.x - 1) * 8 + threadIdx.x / 32;
    if (i < p.m * (p.k / 32))
        quant_group(expand(p.x[i * 32 + threadIdx.x % 32]), DecodeScratch<16>(p).input[i], err);
}

// A short list can hold more consecutive K groups per job in the same
// LDS allocation. Capacity stays a multiple of both reduction widths.
template <unsigned M, bool First, bool Shared, unsigned Capacity, bench::Load Policy,
          unsigned Full = 0, unsigned Size>
__device__ __forceinline__ void dedup_rows(const auto &p, DecodeScratch<Size> s,
                                           const ExpertJobs<Size> &list,
                                           Group *cache, float (*tile)[32], unsigned *err,
                                           unsigned rows = M) {
    // Snapshot the descriptor before the K loop. A reference forces
    // repeated global pointer loads across the LDS barriers.
    auto w = expert<Shared>(p, Shared ? p.experts : list.id);
    constexpr unsigned lanes = First ? 32 : 8;
    unsigned t = threadIdx.x, lane = t % lanes;
    unsigned col = blockIdx.x * (blockDim.x / lanes) + t / lanes;
    unsigned blocks = (First ? p.k : p.hidden) / 32;
    auto slot = [&](unsigned r) { return Shared ? r : p.m + list.jobs[r]; };
    // Keep adjacent jobs 68 bytes apart so the unrolled dot products
    // can share one base address. Odd pitches keep the wave on distinct banks.
    constexpr unsigned pitch = M | 1;
    float gate[M]{}, up[M]{};
    for (unsigned start = 0; start < blocks; start += Capacity) {
        unsigned count = min(Capacity, blocks - start);
        if (start) sync_lds();
        constexpr unsigned words = sizeof(Group) / sizeof(unsigned);
        for (unsigned i = t; i < rows * Capacity * words; i += blockDim.x) {
            unsigned r = i / (Capacity * words), offset = i % (Capacity * words);
            if (offset >= count * words) continue;
            unsigned src = First ? (Shared ? r : list.jobs[r] / p.topk) : slot(r);
            auto *a = (First ? s.input : s.mid) + src * blocks + start;
            auto *dst = cache + (offset / words) * pitch + r;
            __builtin_memcpy(reinterpret_cast<char *>(dst) + (offset % words) * 4,
                             reinterpret_cast<const char *>(a) + offset * 4, 4);
        }
        sync_lds();
        if constexpr (!Shared && M == 1 && (First ? Capacity <= 192 : Capacity == 24)) {
            // No other job needs these weights. Keep the next K-group in flight
            // while consuming the current 128-bit group directly.
            auto &m1 = First ? w.w1 : w.w2;
            auto fetch_g = [&](const auto &mat, unsigned b) {
                return weight_load<Policy, Words4>(mat.data, (size_t(col) * blocks + start + b) * 16);
            };
            Words4 w1_cur{}, w3_cur{};
            float s1_cur = 0.f, s3_cur = 0.f;
            if (lane < count) {
                w1_cur = fetch_g(m1, lane);
                s1_cur = factor<false>(m1, col, blocks, start + lane, err);
                if constexpr (First) {
                    w3_cur = fetch_g(w.w3, lane);
                    s3_cur = factor<false>(w.w3, col, blocks, start + lane, err);
                }
            }
            for (unsigned b = lane; b < count; b += lanes) {
                Words4 cw1 = w1_cur, cw3 = w3_cur;
                float cs1 = s1_cur, cs3 = s3_cur;
                if (b + lanes < count) {
                    w1_cur = fetch_g(m1, b + lanes);
                    s1_cur = factor<false>(m1, col, blocks, start + b + lanes, err);
                    if constexpr (First) {
                        w3_cur = fetch_g(w.w3, b + lanes);
                        s3_cur = factor<false>(w.w3, col, blocks, start + b + lanes, err);
                    }
                }
                gate[0] += dot_mxfp4_loaded(cache[b], cw1, cs1);
                if constexpr (First) up[0] += dot_mxfp4_loaded(cache[b], cw3, cs3);
            }
        } else {
            for (unsigned b = lane; b < count; b += lanes) {
                shared_dot<M, Shared, Policy, Full>(gate, cache + b * pitch, 1, First ? w.w1 : w.w2,
                                                    col, blocks, start + b, err, rows);
                if constexpr (First)
                    shared_dot<M, Shared, Policy, Full>(up, cache + b * pitch, 1, w.w3, col, blocks,
                                                        start + b, err, rows);
            }
        }
    }
#pragma unroll
    for (unsigned r = 0; r < M; ++r) {
        if (r >= Full && r >= rows) continue;
        if constexpr (First) {
            float g = sum_wave(gate[r]), u = sum_wave(up[r]);
            if (!lane) {
                float route = Shared ? 1.f : p.routes[list.jobs[r]];
                tile[r][t / 32] = finish_hidden(g, u, route, err);
            }
        } else {
            gate[r] = sum_wave<8>(gate[r]);
            if (!lane) store(s.partial, HM_BF16, slot(r) * p.k + col, gate[r], err);
        }
    }
    if constexpr (First) {
        sync_lds();
        unsigned r = t / 32;
        if (r < rows)
            quant_group(tile[r][lane], s.mid[slot(r) * (p.hidden / 32) + blockIdx.x], err);
    }
}

// Keep a decoded weight group in registers while 16-job activation slabs
// pass through LDS. Even an expert selected by all 64 rows is read once.
template <bool First, bool Shared, unsigned Limit = 64, unsigned Full = 0>
__device__ __forceinline__ void dedup_long(const auto &p, DecodeScratch<64> s,
                                          const ExpertJobs<64> &list, Group *cache,
                                          float (*gate)[32], unsigned rows, unsigned *err) {
    const auto &w = expert<Shared>(p, Shared ? p.experts : list.id);
    constexpr unsigned lanes = First ? 32 : 8, slab = 16, words = sizeof(Group) / 4;
    static_assert(Full <= Limit && Full % slab == 0);
    unsigned t = threadIdx.x, lane = t % lanes, col = blockIdx.x * 32 + t / lanes;
    unsigned blocks = (First ? p.k : p.hidden) / 32;
    auto slot = [&](unsigned r) { return Shared ? r : p.m + list.jobs[r]; };
    // One projection at a time keeps the lane sums in registers.
    for (unsigned q = 0; q < (First ? 2 : 1); ++q) {
        auto matrix = First ? (q ? w.w3 : w.w1) : w.w2;
        float sums[Limit]{};
        for (unsigned z = 0; z < blocks; z += lanes) {
            Group weight{};
            if (z + lane < blocks) weight = decode_group<Shared>(matrix, col, blocks, z + lane, err);
            auto consume = [&]<unsigned base>() {
                if (base >= Full && base >= rows) return;
                sync_lds();
                for (unsigned i = t; i < slab * lanes * words; i += lanes * 32) {
                    unsigned r = base + i / (words * lanes), b = i / words % lanes;
                    if ((base >= Full && r >= rows) || z + b >= blocks) continue;
                    unsigned src = First ? (Shared ? r : list.jobs[r] / p.topk) : slot(r);
                    auto *a = (First ? s.input : s.mid) + src * blocks + z + b;
                    unsigned offset = i % words * 4;
                    auto *dst = cache + b * (slab + 1) + (r - base);
                    __builtin_memcpy(reinterpret_cast<char *>(dst) + offset,
                                     reinterpret_cast<const char *>(a) + offset, 4);
                }
                sync_lds();
                if (z + lane < blocks) {
#pragma unroll
                    for (unsigned j = 0; j < slab; ++j) {
                        __builtin_amdgcn_sched_barrier(0);
                        if (base < Full || base + j < rows)
                            sums[base + j] += group_product(cache[lane * (slab + 1) + j], weight);
                    }
                }
            };
            consume.template operator()<0>();
            consume.template operator()<16>();
            if constexpr (Limit == 64) {
                consume.template operator()<32>();
                consume.template operator()<48>();
            }
        }
#pragma unroll
        for (unsigned r = 0; r < Limit; ++r) {
            if (r >= Full && r >= rows) continue;
            __builtin_amdgcn_sched_barrier(0);
            float sum = sum_wave<lanes>(sums[r]);
            if (lane) continue;
            if constexpr (First) {
                auto &v = gate[r][t / lanes];
                v = q ? finish_hidden(v, sum, Shared ? 1.f : p.routes[list.jobs[r]], err) : sum;
            } else
                store(s.partial, HM_BF16, slot(r) * p.k + col, sum, err);
        }
    }
    if constexpr (First) {
        sync_lds();
        for (unsigned r = t / 32; r < rows; r += 32)
            quant_group(gate[r][lane], s.mid[slot(r) * (p.hidden / 32) + blockIdx.x], err);
    }
}

// The common 1-3 job grid never reserves registers or LDS for a long
// list. Fold the less frequent lists into the shared expert's launch.
template <bool First, unsigned Size, bench::Load Policy, unsigned Limit>
__global__ void dedup_shared_long(auto p, unsigned *err, unsigned skip_shared) {
    DecodeScratch<Size> s(p);
    unsigned entry = blockIdx.y + skip_shared;
    if (!s.schedule->count || entry > s.schedule->long_count) return;
    static_assert((Size == 16 && (Limit == 8 || Limit == 16)) ||
                  (Size == 64 && (Limit == 32 || Limit == 64)));
    constexpr unsigned rows = Limit == 8 ? 8 : 16;
    // Small decode has at least five shared rows. Routed lists contain
    // at least two jobs, or at least four after the short tail is handled.
    constexpr unsigned capacity = First ? 32 : Limit == 64 ? 16 : Limit == 8 ? 24 : 32;
    // Above 32 rows the shared expert fills two slabs. A routed list
    // reaching dedup_long fills at least one.
    constexpr unsigned full = Limit == 64 ? 16 : 0;
    __shared__ Group cache[(rows + 1) * capacity];
    __shared__ float tile[First ? Limit : 1][32];
    if (!entry) {
        const auto &unused = s.schedule->active[0];
        if constexpr (Size == 64)
            dedup_long<First, true, Limit, 2 * full>(p, s, unused, cache, tile, p.m, err);
        else
            dedup_rows<rows, First, true, capacity, Policy, Limit == 8 ? 5 : 0>(
                p, s, unused, cache, tile, err, p.m);
    } else {
        const auto &list = s.schedule->active[8 * Size - entry];
        if constexpr (Size == 64)
            if (list.count > 16)
                return dedup_long<First, false, Limit, full>(
                    p, s, list, cache, tile, list.count, err);
        if constexpr (Limit == 64) {
            // Seven rows at twice the depth still fit in 17 strips.
            if (list.count <= 7)
                return dedup_rows<7, First, false, 2 * capacity, Policy>(
                    p, s, list, cache, tile, err, list.count);
        }
        if constexpr (Limit == 8) {
            if (list.count <= 3)
                return dedup_rows<3, First, false, First ? 96 : 24, Policy, 2>(
                    p, s, list, cache, tile, err, list.count);
        }
        dedup_rows<rows, First, false, capacity, Policy, Limit == 8 ? 4 : 0>(
            p, s, list, cache, tile, err, list.count);
    }
}

// The choice is uniform across the block. Keep the same wave reduction
// for W13 and eight-lane reduction for W2 as persistent_fast.
template <unsigned M, bool First, bool Shared, unsigned Size, bench::Load Policy>
__global__ void dedup_project(auto p, unsigned *err) {
    DecodeScratch<Size> s(p);
    constexpr bool short_only = M <= 3;
    unsigned count = s.schedule->count;
    if constexpr (short_only) count -= s.schedule->long_count;
    if (blockIdx.y >= count) return;
    const auto &list = s.schedule->active[blockIdx.y];
    constexpr unsigned max_rows = Size > 16 && !short_only ? Size : M;
    // Five waves of K groups and three eight-lane passes cover the
    // common single row. All depths preserve the original lane sequence.
    constexpr unsigned strips = First && short_only ? (M == 1 ? 5 : 6) : M + 1;
    constexpr unsigned down = M <= 2 ? 24 : 32;
    __shared__ Group cache[!First && M <= 2 ? (M | 1) * down : strips * 32];
    __shared__ float tile[First ? max_rows : 1][32];
    if constexpr (Size > 16 && !short_only) {
        static_assert(M == 16);
        if (Shared || list.count > M)
            return dedup_long<First, Shared>(p, s, list, cache, tile, Shared ? p.m : list.count, err);
    }
    if constexpr (!Shared) {
        auto exact = [&]<unsigned Rows>() {
            constexpr unsigned capacity = First ? strips / (Rows | 1) * 32 : down;
            dedup_rows<Rows, First, false, capacity, Policy>(p, s, list, cache, tile, err);
        };
        if constexpr (M <= 2) {
            if constexpr (M == 2)
                if (list.count == 2) return exact.template operator()<2>();
            return exact.template operator()<1>();
        } else switch (list.count) {
        case 1: return exact.template operator()<1>();
        case 2: return exact.template operator()<2>();
        case 3: return exact.template operator()<3>();
        }
    }
    if constexpr (!short_only)
        dedup_rows<M, First, Shared, 32, Policy>(p, s, list, cache, tile, err,
                                                Shared ? p.m : list.count);
}

// The native BF16 shared expert has no activation quantizer. Use the same
// four independent FMA chains and lane tree as the dense decode path.
template <unsigned M>
__device__ void shared_bf16_dot(const hm_bf16 *x, const hm_bf16 *w, unsigned k, unsigned rows,
                               float (&sum)[M]) {
    float acc[M][4]{};
    for (unsigned i = (threadIdx.x % 32) * 8; i < k; i += 256) {
        auto v = __builtin_nontemporal_load(reinterpret_cast<const Eight *>(w + i));
#pragma unroll
        for (unsigned r = 0; r < M; ++r) {
            if (r >= rows) continue;
            if (r && !(r % 2)) __builtin_amdgcn_sched_barrier(0);
            dense_accumulate(acc[r], v, load<Eight>(x + r * k + i));
        }
    }
#pragma unroll
    for (unsigned r = 0; r < M; ++r) {
        auto &a = acc[r];
        sum[r] = sum_wave((a[0] + a[1]) + (a[2] + a[3]));
    }
}

template <unsigned M, bool First, unsigned Size>
__global__ void dedup_bf16(hm_moe_dedup p, unsigned *err) {
    DecodeScratch<Size> s(p);
    if (!s.schedule->count) return;
    unsigned first = Size > 16 ? blockIdx.y * M : 0, rows = Size > 16 ? min(M, p.m - first) : p.m;
    unsigned col = blockIdx.x * 4 + threadIdx.x / 32;
    auto *mid = reinterpret_cast<hm_bf16 *>(s.mid);
    float gate[M], up[M];
    if constexpr (First) {
        shared_bf16_dot(p.x + first * p.k, p.shared_w1_bf16 + size_t(col) * p.k, p.k, rows, gate);
        shared_bf16_dot(p.x + first * p.k, p.shared_w3_bf16 + size_t(col) * p.k, p.k, rows, up);
    } else
        shared_bf16_dot(mid + first * p.hidden, p.shared_w2_bf16 + size_t(col) * p.hidden,
                        p.hidden, rows, gate);
    if (threadIdx.x % 32) return;
#pragma unroll
    for (unsigned r = 0; r < M; ++r) {
        if (r >= rows) continue;
        if constexpr (First)
            store(mid, HM_BF16, (first + r) * p.hidden + col,
                  finish_hidden(gate[r], up[r], 1.f, err), err);
        else
            store(s.partial, HM_BF16, (first + r) * p.k + col, gate[r], err);
    }
}

template <unsigned Rows>
__global__ void dedup_reduce(hm_moe_dedup p, unsigned *err) {
    DecodeScratch<Rows> s(p);
    unsigned i = blockIdx.x * 256 + threadIdx.x;
    if (!s.schedule->count || i >= p.m * p.k) return;
    unsigned r = i / p.k, col = i % p.k, order = s.schedule->order[r];
    float sum = 0;
    for (unsigned j = 0; j < p.topk; ++j, order >>= 3)
        sum += expand(s.partial[(p.m + r * p.topk + (order & 7)) * p.k + col]);
    store(p.y, HM_FP32, i, sum + expand(s.partial[i]), err);
}
} // namespace

size_t hm_moe_decode_dedup_scratch_bytes(unsigned m, unsigned k, unsigned h, unsigned experts,
                                         unsigned topk) {
    if (!m || m > 64 || !topk || topk > 8 || experts < topk || experts > 512 ||
        !k || k % 32 || k > 65536 || !h || h % 32 || h > 65536)
        return 0;
    size_t jobs = m * (topk + 1);
    return hm::schedule_bytes(m) + jobs * k * sizeof(hm_bf16) +
           (jobs * h + m * k) / 32 * sizeof(Group);
}

template <bench::Load Policy>
static hm_status_t launch_dedup(hm_context c, auto p, const float *logits = nullptr,
                               const float *bias = nullptr, unsigned *ids = nullptr,
                               float *routes = nullptr, bool rounded = false, bool allow_split = false,
                               bool force_fused = false) {
    const Tier1Gate gate = tier1_fusions_gate();
    if (gate == Tier1Gate::Invalid) return HM_INVALID_ARGUMENT;
    size_t bytes = hm_moe_decode_dedup_scratch_bytes(p.m, p.k, p.hidden, p.experts, p.topk);
    bool native = p.shared_w1_bf16 || p.shared_w3_bf16 || p.shared_w2_bf16;
    if (!bytes || !valid(c) || !aligned(p.scratch) || p.scratch_bytes < bytes ||
        !aligned(p.x) || !aligned(p.expert, alignof(hm_expert)) || !aligned(p.ids, 4) ||
        !aligned(p.routes, 4) || !aligned(p.y, 4) ||
        (native && (!aligned(p.shared_w1_bf16) || !aligned(p.shared_w3_bf16) ||
                    !aligned(p.shared_w2_bf16))))
        return HM_INVALID_ARGUMENT;
    const bool use_fused = HM_TIER1_EAGER_FUSIONS && (force_fused || gate == Tier1Gate::Enabled);
    auto run = [&]<unsigned M, unsigned Size = 16, unsigned Limit = Size == 16 ? 16 : 32>() {
        constexpr bool split = M <= 3;
        constexpr unsigned short_cap = M <= 2 ? M : 3;
        if (use_fused) {
            constexpr unsigned sched_threads = Size == 16 ? 256 : 512;
            constexpr unsigned sched_waves = sched_threads / 32;
            const unsigned quant_blocks = (p.m * (p.k / 32) + sched_waves - 1) / sched_waves;
            if (logits)
                route_schedule_and_quant<split, short_cap>
                    <<<1 + (p.m * (p.k / 32) + 7) / 8, 256, 0, stream(c)>>>(
                        p, logits, bias, ids, routes, rounded, c.device_error);
            else
                dedup_schedule_and_quant<Size, split, short_cap>
                    <<<1 + quant_blocks, sched_threads, 0, stream(c)>>>(p, c.device_error);
            if (launched() != HM_OK) return HM_HIP_ERROR;
        } else {
            if (logits)
                route_schedule<split, short_cap><<<1, 256, 0, stream(c)>>>(
                    p, logits, bias, ids, routes, rounded, c.device_error);
            else if constexpr (M <= 2)
                small_schedule<M><<<1, 64, 0, stream(c)>>>(p, c.device_error);
            else
                dedup_schedule<Size, split>
                    <<<1, Size == 16 ? 256 : 512, 0, stream(c)>>>(p, c.device_error);
            if (launched() != HM_OK) return HM_HIP_ERROR;
            dedup_quant<Size><<<(p.m * (p.k / 32) + 3) / 4, 128, 0, stream(c)>>>(p, c.device_error);
            if (launched() != HM_OK) return HM_HIP_ERROR;
        }
        auto project = [&]<bool First>() {
            unsigned n = First ? p.hidden : p.k;
            // Reuse each W2 activation tile across four times as many columns.
            // Both small split queues use dedup_rows with eight lanes per column.
            const unsigned columns = !First && split && Size == 16 && n % 128 == 0 &&
                                     n / 128 >= HM_TARGET_WGPS ? 128 : 32;
            const unsigned threads = columns * (First ? 32 : 8);
            dim3 grid(n / columns, std::min(p.m * p.topk, p.experts));
            dedup_project<M, First, false, Size, Policy>
                <<<grid, threads, 0, stream(c)>>>(p, c.device_error);
            if (launched() != HM_OK) return HM_HIP_ERROR;
            bool split_k = First && !native && allow_split &&
                           shared_split_fits(p.k, p.hidden, p.topk, HM_TARGET_WGPS);
            if (split_k) {
                DecodeScratch<Size> s(p);
                auto status = shared_split<Policy>(c, {p.expert + p.experts, s.input, s.mid,
                    reinterpret_cast<float *>(s.partial), &s.schedule->count, p.m, p.k, p.hidden});
                if (status != HM_OK || !split) return status;
            }
            if constexpr (split) {
                dim3 combined(grid.x, !split_k + std::min(p.m * p.topk / (M + 1), p.experts));
                dedup_shared_long<First, Size, Policy, Limit>
                    <<<combined, threads, 0, stream(c)>>>(p, c.device_error, split_k);
            } else if (native)
                dedup_bf16<M, First, Size><<<dim3(n / 4, (p.m + M - 1) / M), 128, 0, stream(c)>>>(
                    p, c.device_error);
            else
                dedup_project<M, First, true, Size, Policy>
                    <<<grid.x, threads, 0, stream(c)>>>(static_cast<hm_moe_dedup>(p), c.device_error);
            return launched();
        };
        if (project.template operator()<true>() != HM_OK ||
            project.template operator()<false>() != HM_OK)
            return HM_HIP_ERROR;
        dedup_reduce<Size><<<(p.m * p.k + 255) / 256, 256, 0, stream(c)>>>(p, c.device_error);
        return launched();
    };
    if (!native && p.m >= 9) {
        if (p.m <= 16) return run.template operator()<3>();
        if constexpr (Policy == bench::Load::nt) {
            if (p.m <= 32) return run.template operator()<3, 64>();
            return run.template operator()<3, 64, 64>();
        }
    }
    if (!native && !allow_split && p.topk == 6 && p.m >= 5 && p.m <= 8)
        return run.template operator()<1, 16, 8>();
    if (p.m <= 4) return run.template operator()<4>();
    if (p.m <= 8) return run.template operator()<8>();
    if (p.m <= 16) return run.template operator()<16>();
    if constexpr (Policy == bench::Load::nt) return run.template operator()<16, 64>();
    return HM_INVALID_ARGUMENT;
}

hm_status_t hm_moe_decode_dedup(hm_context c, hm_moe_dedup p) {
    return launch_dedup<bench::Load::nt>(c, p);
}

hm_status_t hm_moe_decode_dedup_u2(hm_context c, hm_moe_dedup_u2 p) {
    if (!aligned(p.routed, alignof(hm_expert_u2))) return HM_INVALID_ARGUMENT;
    return launch_dedup<bench::Load::nt>(c, U2<hm_moe_dedup>{p.base, p.routed});
}

hm_status_t hm_topk6_dedup_schedule(hm_context c, const float *logits, const float *bias,
                                   unsigned *ids, float *routes, hm_moe_dedup p, int round_bf16) {
    if (p.m < 2 || p.m > 16 || p.topk != 6 || !aligned(logits, 4) || !aligned(bias, 4) ||
        (round_bf16 != 0 && round_bf16 != 1))
        return HM_INVALID_ARGUMENT;
    p.ids = ids;
    p.routes = routes;
    return launch_dedup<bench::Load::nt>(c, p, logits, bias, ids, routes, round_bf16);
}

hm_status_t hm_topk6_dedup_schedule_u2(hm_context c, const float *logits, const float *bias,
                                      unsigned *ids, float *routes, hm_moe_dedup_u2 p,
                                      int round_bf16) {
    if (!HM_TIER1_EAGER_FUSIONS || p.base.m < 2 || p.base.m > 16 || p.base.topk != 6 ||
        !aligned(logits, 4) || !aligned(bias, 4) || !aligned(p.routed, alignof(hm_expert_u2)) ||
        (round_bf16 != 0 && round_bf16 != 1))
        return HM_INVALID_ARGUMENT;
    p.base.ids = ids;
    p.base.routes = routes;
    return launch_dedup<bench::Load::nt>(c, U2<hm_moe_dedup>{p.base, p.routed}, logits, bias, ids,
                                         routes, round_bf16, false, true);
}

hm_status_t hm::bench::dedup(hm_context c, hm_moe_dedup p, Load mode, bool split_k) {
    if (p.m > 16 || uint64_t(p.k) * p.hidden > UINT32_MAX) return HM_INVALID_ARGUMENT;
    return with_load(mode, [&]<Load Policy>() {
        return launch_dedup<Policy>(c, p, nullptr, nullptr, nullptr, nullptr, false, split_k);
    });
}

namespace {
// With up to eight rows a wave can hold two columns of accumulators.
// Both use the same activation fragment and retain GEMV's lane reduction.
template <unsigned M, unsigned Lanes, bench::Load Policy, unsigned Columns, class X>
__global__ void grouped_fp8_rows(const X *x, hm_weights w, hm_bf16 *y, unsigned m,
                                 unsigned n, unsigned blocks, unsigned *err) {
    using Shape = bench::Fp8Shape<Lanes, Columns>;
    constexpr bool shuffle = M == 8 && Lanes == 32 && Columns == 1 &&
                             std::is_same_v<X, hm_bf16>;
    static_assert(Columns == 1 || M == 6 || M == 8);
    if constexpr (M <= 9) m = M;
    __shared__ Group cache[M * 32];
    size_t g = blockIdx.y, groups = gridDim.y;
    unsigned t = threadIdx.x, lane = t % Lanes;
    unsigned col = Shape::column(blockIdx.x, t);
    w = fp8_group(w, g, n, blocks);
    float sum[Columns][M]{};
    const bool stagger = Lanes == 32 && blocks >= 128 && blocks <= gemv_capacity && !(blocks % 64);
    const unsigned tiles = (blocks + 31) / 32;
    const unsigned tshift = stagger ? (blockIdx.x % tiles) : 0u;
    const unsigned lshift = stagger ? (((col / 2) & 3) * 8) : 0u;
    for (unsigned it = 0; it < tiles; ++it) {
        unsigned tile = it + tshift;
        if (tile >= tiles) tile -= tiles;
        unsigned start = tile * 32;
        unsigned count = min(32u, blocks - start);
        if (it) sync_lds();
        for (unsigned i = t; i < m * 32 * 4; i += Shape::threads) {
            unsigned r = i / 128, b = i / 4 % 32;
            if (b >= count) continue;
            auto v = activation_strip(x, ((r * groups + g) * blocks + start + b) * 32 + (i % 4) * 8);
            quant_strip<shuffle>(cache[i / 4], i % 4, v, err);
        }
        sync_lds();
        if (col >= n) continue;
        for (unsigned step = lane; step < count; step += Lanes) {
            unsigned b = stagger ? ((step + lshift) & 31) : step;
            if constexpr (Columns == 1) {
                shared_dot<M, true, Policy>(sum[0], cache + b, 32, w, col, blocks, start + b, err, m);
            } else {
                auto lo = decode_group<true, Policy>(w, col, blocks, start + b, err);
                Group hi{};
                if (col + 1 < n) hi = decode_group<true, Policy>(w, col + 1, blocks, start + b, err);
#pragma unroll
                for (unsigned r = 0; r < M; ++r) {
                    const auto a = cache[32 * r + b];
                    sum[0][r] += group_product(a, lo);
                    sum[1][r] += group_product(a, hi);
                    __builtin_amdgcn_sched_barrier(0);
                }
            }
        }
    }
#pragma unroll
    for (unsigned j = 0; j < Columns; ++j) {
        if (col + j >= n) continue;
#pragma unroll
        for (unsigned r = 0; r < M; ++r) {
            if (r >= m) continue;
            float v = sum[j][r];
            if constexpr (shuffle) {
#pragma unroll
                for (unsigned mask = Lanes / 2; mask; mask >>= 1)
                    v += __shfl_xor(v, mask, Lanes);
            } else
                v = sum_wave<Lanes>(v);
            if (!lane) store(y, HM_BF16, (r * groups + g) * n + col + j, v, err);
        }
    }
}

// Two or three 16-row panels share the decoded weight fragment. Preserve
// the exact K partition and final wave order of the ungrouped projection.
template <unsigned Waves, unsigned Bands, class X>
__global__ void grouped_fp8_tile(const X *x, hm_weights w, hm_bf16 *y, unsigned m, unsigned n,
                                 unsigned blocks, unsigned *err) {
    unsigned t = threadIdx.x, wave = t / 32, half = t / 16 % 2, lane = t % 16;
    unsigned row = blockIdx.y * (16 * Bands), col = blockIdx.x * 16 + lane;
    size_t group = blockIdx.z, groups = gridDim.z;
    if constexpr (std::is_same_v<X, uint8_t>)
        x = packed_group(x, group, blocks);
    else
        x += group * blocks * 32;
    w = fp8_group(w, group, n, blocks);
    Acc total[Bands]{};
    for (unsigned z = wave; z < blocks; z += Waves) {
        auto in = fetch<true>(x, w, row + lane, col, half, m, n, blocks, z, groups);
        auto weight = decode_weight<true>(in.w, err);
        if (in.scale == 255) reject(err);
        float sw = scale(in.scale);
        Fragment bw = other_half(weight);
#pragma unroll
        for (unsigned i = 0; i < Bands; ++i) {
            if (row + i * 16 >= m) break;
            Fragment a = i ? fetch_activation(x, row + i * 16 + lane, half, m, blocks, z, groups)
                           : in.x;
            float high = peak<16>(a, err);
            float sx = activation_scale(fmaxf(high, exchange<16>(high)));
            float inv = inverse_activation_scale(sx);
#pragma unroll
            for (unsigned j = 0; j < 16; ++j) a[j] = round_e4m3(expand(a[j]) * inv);
            Fragment ax = other_half(a);
            Acc part = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                half ? ax : a, half ? bw : weight, Acc{});
            part = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                half ? a : ax, half ? weight : bw, part);
#pragma unroll
            for (unsigned j = 0; j < 8; ++j)
                total[i][j] += part[j] * wmma_scale(sx, half, j) * sw;
        }
    }
    if constexpr (Waves == 1) {
#pragma unroll
        for (unsigned j = 0; j < 8 * Bands; ++j) {
            unsigned r = row + j * 2 + half;
            if (r < m && col < n)
                store(y, HM_BF16, (r * groups + group) * n + col, total[j / 8][j % 8], err);
        }
        return;
    }
    __shared__ float partial[8 * Bands][Waves][32];
#pragma unroll
    for (unsigned j = 0; j < 8 * Bands; ++j) partial[j][wave][t % 32] = total[j / 8][j % 8];
    sync_lds();
    for (unsigned j = wave; j < 8 * Bands; j += Waves) {
        unsigned r = row + j * 2 + half;
        if (r >= m || col >= n) continue;
        float sum = 0;
#pragma unroll
        for (unsigned w = 0; w < Waves; ++w) sum += partial[j][w][t % 32];
        store(y, HM_BF16, (r * groups + group) * n + col, sum, err);
    }
}

template <bench::Load Policy = bench::Load::nt, class X>
hm_status_t grouped_fp8(hm_context c, const X *x, hm_weights w, hm_bf16 *y, unsigned m,
                        unsigned groups, unsigned n, unsigned k, bool two_columns = false) {
    constexpr bool packed = std::is_same_v<X, uint8_t>;
    if (!valid(c) || !aligned(x, packed ? 1 : 16) || !aligned(w.data) || !w.scales ||
        !aligned(y, 2) || !m || m > 65535 * 64 || !groups || groups > 65535 || !n ||
        n > INT32_MAX || !k || k % (packed ? 512 : 32) || size_t(groups) * n > PTRDIFF_MAX / k ||
        size_t(m) * groups > PTRDIFF_MAX / 2 / std::max(k, n))
        return HM_INVALID_ARGUMENT;
    if constexpr (packed) {
        size_t rows = size_t(m) * groups;
        uintptr_t src = uintptr_t(x), dst = uintptr_t(y);
        if (src <= dst ? dst - src < rows * (k / 512) * HM_WINDOW_BYTES
                       : src - dst < rows * n * sizeof(*y))
            return HM_INVALID_ARGUMENT;
    }
    if (m <= 16) {
        if constexpr (!packed) {
            if (m == 1) {
                launch_gemv<true, false, true, Policy>(c, x, w, {}, y, HM_BF16, n, k / 32, groups);
                return launched();
            }
        }
        auto run = [&]<unsigned M, unsigned Columns = 1>() {
            auto launch = [&]<unsigned Lanes>() {
                using Shape = bench::Fp8Shape<Lanes, Columns>;
                dim3 grid((n + Shape::cols - 1) / Shape::cols, groups);
                grouped_fp8_rows<M, Lanes, Policy, Columns><<<grid, Shape::threads, 0, stream(c)>>>(
                    x, w, y, m, n, k / 32, c.device_error);
            };
            if (k / 32 < 32)
                launch.template operator()<8>();
            else
                launch.template operator()<32>();
            return launched();
        };
        if constexpr (packed)
            if (m == 1) return run.template operator()<1>();
        if constexpr (!packed) {
            if (two_columns && m == 6) return run.template operator()<6, 2>();
            if (two_columns && m == 8) return run.template operator()<8, 2>();
        }
        if (m <= 8) return dispatch_rows(m, run);
        if (m == 9) return run.template operator()<9>();
        return run.template operator()<16>();
    }
    if (m <= 48 || (m <= 64 && gemm_cols(m, n) == 16)) {
        auto run = [&]<unsigned Waves, unsigned Bands>() {
            dim3 grid((n + 15) / 16, (m + 16 * Bands - 1) / (16 * Bands), groups);
            grouped_fp8_tile<Waves, Bands><<<grid, 32 * Waves, 0, stream(c)>>>(
                x, w, y, m, n, k / 32, c.device_error);
            return launched();
        };
        if (m > 32 && m <= 48) {
            if (gemm_cols(m, n) != 16) return run.template operator()<1, 3>();
            return run.template operator()<4, 3>();
        }
        if (gemm_cols(m, n) != 16) return run.template operator()<1, 2>();
        if (m <= 32 && k / 32 >= 64) return run.template operator()<8, 2>();
        return run.template operator()<4, 2>();
    }
    launch_gemm<true>(c, x, w, y, HM_BF16, m, n, k / 32, groups);
    return launched();
}
} // namespace

hm_status_t hm::bench::fp8(hm_context c, const hm_bf16 *x, hm_weights w, hm_bf16 *y,
                           unsigned m, unsigned groups, unsigned n, unsigned k, Load mode,
                           bool two_columns) {
    if (m > 16 || (two_columns && m != 6 && m != 8) || uint64_t(n) * k > UINT32_MAX)
        return HM_INVALID_ARGUMENT;
    return with_load(mode, [&]<Load Policy>() {
        return grouped_fp8<Policy>(c, x, w, y, m, groups, n, k, two_columns);
    });
}

hm_status_t hm_fp8_ue8m0_grouped_gemm_bf16(hm_context c, const hm_bf16 *x, hm_weights w, hm_bf16 *y,
                                           unsigned m, unsigned groups, unsigned n, unsigned k) {
    if (m == 1) return hm_fp8_ue8m0_grouped_gemv_bf16(c, x, w, y, groups, n, k);
    return grouped_fp8(c, x, w, y, m, groups, n, k);
}

hm_status_t hm_fp8_ue8m0_grouped_gemm_bf16_from_packed(
    hm_context c, const uint8_t *x, hm_weights w, hm_bf16 *y, unsigned m, unsigned groups,
    unsigned n, unsigned k) {
    return grouped_fp8(c, x, w, y, m, groups, n, k);
}
