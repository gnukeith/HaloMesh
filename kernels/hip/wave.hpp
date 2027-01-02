#pragma once

namespace hm {
// PERMLANEX16 swaps the 16-lane rows. Keep each lane's position in its row.
constexpr unsigned perm_lo = 0x76543210, perm_hi = 0xfedcba98;
constexpr unsigned swizzle_xor(unsigned mask) { return 31 | (mask << 10); }
constexpr unsigned quad_xor(unsigned mask) { return mask == 2 ? 0x4e : 0xb1; }
constexpr unsigned even_column(unsigned i) { return 0x22222222u * i; }

#ifdef __HIPCC__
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

// All lanes in an aligned group hold its total. A prefix needs the
// adjacent group only in the upper half, and a suffix in the lower.
template <bool Suffix>
__device__ __forceinline__ unsigned scan_wave(unsigned value, unsigned lane) {
    unsigned result = value;
    auto merge = [&]<unsigned D>() {
        unsigned adjacent = exchange<D>(value);
        if (bool(lane & D) != Suffix) result += adjacent;
        value += adjacent;
    };
    merge.template operator()<1>();
    merge.template operator()<2>();
    merge.template operator()<4>();
    merge.template operator()<8>();
    merge.template operator()<16>();
    return result;
}

// Both halves hold the same 16 scales. Move the odd ones into even
// positions in the high half, then broadcast column 2*i in each half.
__device__ __forceinline__ float wmma_scale(float scale, unsigned half, unsigned i) {
    auto other = exchange<1>(scale);
    auto u = __builtin_bit_cast(unsigned, half ? other : scale);
    unsigned column = even_column(i);
    return __builtin_bit_cast(float, __builtin_amdgcn_permlane16(0, u, column, column, false, true));
}

// Keep the descending XOR tree. In particular the last two adds round
// separately, even on a target with packed arithmetic.
template <unsigned Width = 32> __device__ __forceinline__ float sum_wave(float v) {
    if constexpr (Width >= 32) v += exchange<16>(v);
    if constexpr (Width >= 16) v += exchange<8>(v);
    if constexpr (Width >= 8) v += exchange<4>(v);
    if constexpr (Width >= 4)
        asm("v_add_f32_dpp %0, %1, %1 quad_perm:[2,3,0,1]" : "=v"(v) : "v"(v));
    if constexpr (Width >= 2)
        asm("v_add_f32_dpp %0, %1, %1 quad_perm:[1,0,3,2]" : "=v"(v) : "v"(v));
    return v;
}

template <unsigned Width> __device__ __forceinline__ float maximum(float v) {
    static_assert(Width == 4 || Width == 8 || Width == 16 || Width == 32);
    if constexpr (Width == 32) v = fmaxf(v, exchange<16>(v));
    if constexpr (Width >= 16) v = fmaxf(v, exchange<8>(v));
    if constexpr (Width >= 8) v = fmaxf(v, exchange<4>(v));
    // fmaxf quiets signaling NaNs before applying maxNum. The larger
    // widths have already done that in the first pair above.
    if constexpr (Width == 4)
        asm("v_max_f32_e32 %0, %1, %1" : "=v"(v) : "v"(v));
    asm("v_max_f32_dpp %0, %1, %1 quad_perm:[2,3,0,1]" : "=v"(v) : "v"(v));
    asm("v_max_f32_dpp %0, %1, %1 quad_perm:[1,0,3,2]" : "=v"(v) : "v"(v));
    return v;
}
#endif
} // namespace hm
