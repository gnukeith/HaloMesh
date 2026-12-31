// HALO-28 standalone prototype helper subset, copied verbatim from the
// installed release tree e8c43d42 / guard-04 overlay
// kernels/hip/linear.hip (sha256 40bf078d575bcafaef0e01aaaa7f9c74f0195303ffc278c953fd59b156325366).
// Source line ranges are noted per block. No arithmetic expression is changed.
#pragma once
#include "common.hpp"
#include "packed.hpp"
#include "selection.hpp"
#include "variants.hpp"

namespace halo28 {
using namespace hm;

// guard-04 linear.hip:32-36
using Eight = unsigned short __attribute__((ext_vector_type(8)));
using Words4 = unsigned __attribute__((ext_vector_type(4)));
using Pair = _Float16 __attribute__((ext_vector_type(2)));

// guard-04 linear.hip:38-50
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

// guard-04 linear.hip:52-68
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

// guard-04 linear.hip:79-85
constexpr unsigned gemv_capacity = 160;
// One extra word for the scale also staggers successive groups across LDS banks.
struct Group {
    Pair pairs[16];
    float scale;
};
static_assert(sizeof(Group) == HM_GROUP_BYTES);

// guard-04 linear.hip:681-695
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

// guard-04 linear.hip:793-796
__device__ float finish_hidden(float gate, float up, float route, unsigned *err) {
    if (!isfinite(expand(bf16(gate))) || !isfinite(expand(bf16(up)))) reject(err);
    return expand(bf16(projected_swiglu(gate, up) * route));
}

// guard-04 linear.hip:1043-1073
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

// guard-04 linear.hip:1075-1081
__device__ __forceinline__ float group_product(const Group &x, const Group &w) {
    float part[4]{};
#pragma unroll
    for (unsigned j = 0; j < 16; j++)
        part[j % 4] = __builtin_amdgcn_fdot2(x.pairs[j], w.pairs[j], part[j % 4], false);
    return ((part[0] + part[1]) + (part[2] + part[3])) * x.scale * w.scale;
}

} // namespace halo28
