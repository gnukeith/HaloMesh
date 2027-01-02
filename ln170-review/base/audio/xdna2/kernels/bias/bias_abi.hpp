#pragma once

#include "../gemm_bf16_arg_spec.hpp"

namespace hm::audio::xdna2::bias {

inline constexpr char name[] = "HM_BIAS", instance[] = "HMBIAS";
inline constexpr uint32_t dpu_kernel_id = 0x903, slot = 8, layout_version = 1;
using kernel::opcode;
using kernel::arguments;

// Encoder only. M and N are padded, K is logical. Validate first.
// Every offset below counts BF16 elements, including the bias tail.
struct Layout {
    size_t cols, m, k, n;

    constexpr bool valid() const {
        if ((cols != 1 && cols != 2) ||
            (m != 16 && m != 32 && m != 64 && m != 112 && m != 208 && m != 448)) return false;
        switch (k) {
        case 9: case 256: return n == 256;
        case 768: return n == 768 || n == 1536 || n == 2304 || n == 15104;
        case 2304: case 4096: return n == 768;
        default: return false;
        }
    }
    constexpr size_t logical_n() const { return n == 15104 ? 14965 : n; }
    constexpr size_t padded_k() const { return (k + 63) / 64 * 64; }
    constexpr size_t a_bytes() const { return 2 * m * padded_k(); }
    constexpr size_t b_bytes() const { return 2 * n * (padded_k() / 64) * 65; }
    constexpr size_t c_bytes() const { return 2 * m * n; }

    constexpr kernel::Layout base() const { return {false, cols, m, padded_k(), n}; }
    constexpr size_t a(size_t row, size_t inner) const { return base().a(row, inner); }
    constexpr size_t b(size_t inner, size_t col) const {
        const size_t t = base().b(inner, col);
        return (t / 4096) * 4160 + t % 4096;
    }
    constexpr size_t bias(size_t col) const {
        return (base().b(k - 1, col) / 4096) * 4160 + 4096 + col % 64;
    }
    constexpr size_t c(size_t row, size_t col) const { return base().c(row, col); }
};

} // namespace hm::audio::xdna2::bias
