#pragma once

#include <stdint.h>

namespace hm::audio::xdna2::rowops {
inline uint32_t bits(float x) { return __builtin_bit_cast(uint32_t, x); }
inline float fp(uint32_t x) { return __builtin_bit_cast(float, x); }
inline float widen(uint16_t x) { return fp(uint32_t(x) << 16); }
inline uint16_t narrow(float x) {
    uint32_t u = bits(x);
    return (u + 0x7fffu + ((u >> 16) & 1)) >> 16;
}
inline bool finite(uint16_t x) { return (x & 0x7f80u) != 0x7f80u; }

// Compare m*s*s against 2^power without losing the low bits of the 74-bit product.
[[gnu::noinline]] inline int compare_square(uint32_t m, uint32_t s, unsigned power) {
    uint64_t square = uint64_t(s) * s;
    uint64_t low = uint64_t(uint32_t(square)) * m;
    uint64_t high = (square >> 32) * m + (low >> 32);
    uint64_t target = uint64_t(1) << (power - 32);
    if (high != target) return high < target ? -1 : 1;
    return uint32_t(low) ? 1 : 0;
}

// x is finite, positive and normal after adding epsilon. Find the 24-bit
// significand of 1/sqrt(x), then use an exact halfway comparison for RNE.
inline float reciprocal_root(float x) {
    uint32_t m = (bits(x) & 0x7fffff) | 0x800000;
    int e = int(bits(x) >> 23) - 127;
    int exponent = -(e >> 1) - 1;
    unsigned power = 69 - e - 2 * exponent;
    uint32_t s = 0x800000;
    for (uint32_t bit = 0x400000; bit; bit >>= 1)
        if (compare_square(m, s | bit, power) <= 0) s |= bit;
    int midpoint = compare_square(m, s * 2 + 1, power + 2);
    if (midpoint < 0 || (!midpoint && (s & 1))) ++s;
    return fp((uint32_t(exponent + 126) << 23) + s);
}

// Exact floor(a*b/2^55) for 0 <= a,b <= 2^55.
inline uint64_t mul_q55(uint64_t a, uint64_t b) {
    uint64_t ah = a >> 32, bh = b >> 32;
    uint64_t al = uint32_t(a), bl = uint32_t(b);
    uint64_t middle = ah * bl + bh * al + ((al * bl) >> 32);
    return (ah * bh << 9) + (middle >> 23);
}

[[gnu::noinline]] inline uint32_t rounded_exp_bits(uint64_t y, unsigned n) {
    // 0.5 - 2^-47 <= y/2^55 <= 1 + 2^-47. Include subnormal FP32 outputs.
    int leading = y >= (1ull << 55) ? 55 : (y >= (1ull << 54) ? 54 : 53);
    int exponent = 127 + leading - 55 - int(n);
    int shift = exponent > 0 ? leading - 23 : int(n) - 94;
    uint64_t half = 1ull << (shift - 1);
    uint32_t s = (y + half - 1 + ((y >> shift) & 1)) >> shift;
    return (exponent > 0 ? uint32_t(exponent - 1) << 23 : 0) + s;
}

// Return correctly rounded FP32 exp(-x) or fail closed if the interval straddles
// a rounding boundary. The input is the nonnegative FP32 max-logit difference.
inline bool exp_negative(float x, float &out) {
    if (x >= 104.0f) { out = 0; return true; }
    if (x <= 0x1p-25f) { out = 1; return true; }
    constexpr uint64_t ln2_floor = 24973259072661436ull;
    uint64_t t = uint64_t((bits(x) & 0x7fffff) | 0x800000) << ((bits(x) >> 23) - 95);
    unsigned n = 0;
    // Peano cannot lower the i128 multiply from division by a 64-bit constant.
    for (unsigned bit = 128; bit; bit >>= 1) {
        if (t >= ln2_floor * bit) {
            t -= ln2_floor * bit;
            n |= bit;
        }
    }
    // Range reduction costs <=151 Q55 units (n<=150 and exp' bounded
    // by exp(150/2^55)). Each floored term loses <2 units by induction.
    // For t/2^55 < 0.7, the alternating remainder is <0.7^17/17! < 2^-55.
    uint64_t term = 1ull << 55, sum = term;
    for (unsigned i = 1; i <= 16; ++i) {
        term = mul_q55(term, t) / i;
        sum = i & 1 ? sum - term : sum + term;
    }
    const unsigned bound = n + 36;
    uint32_t lo = rounded_exp_bits(sum - bound, n);
    out = fp(lo);
    return lo == rounded_exp_bits(sum + bound, n);
}
} // namespace hm::audio::xdna2::rowops
