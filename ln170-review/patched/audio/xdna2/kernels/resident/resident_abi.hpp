#pragma once

#include "../bias/bias_abi.hpp"
#include <array>

namespace hm::audio::xdna2::resident {

inline constexpr char name[] = "HM_AUDIO", instance[] = "HMAUDIO";
inline constexpr uint32_t dpu_kernel_id = 0x904, layout_version = 1;
inline constexpr uint32_t physical_columns = 2, units = 1;
using kernel::arguments;
using kernel::opcode;

// Require a single nonzero host unit handle for all nine logical slots.
// The loader must also exclude other resident programs on this device.
constexpr bool one_unit(const std::array<uint64_t, 9> &slots) {
    if (!slots[0]) return false;
    for (auto handle : slots) if (handle != slots[0]) return false;
    return true;
}

enum class Family { Encoder, Decoder, Bias };
struct Matrix {
    Family family;
    size_t m, k, n; // Padded M, logical K, padded N.

    constexpr bool valid() const {
        if (family == Family::Bias) return layout().valid();
        if (family == Family::Decoder)
            return m == 16 && ((k == 1024 && (n == 512 || n == 1024 || n == 3072 || n == 16384)) ||
                               (k == 3072 && n == 1024));
        if (family != Family::Encoder || (m != 16 && m != 32 && m != 64 &&
                                         m != 112 && m != 208 && m != 448)) return false;
        return (k == 768 && (n == 768 || n == 1024 || n == 1536 || n == 2304 || n == 15104)) ||
               (k == 1024 && n == 1024) || ((k == 4096 || k == 2304) && n == 768);
    }
    constexpr bool accepts(uint32_t slot, size_t active_rows) const {
        if (!valid() || !active_rows || active_rows > m) return false;
        if (family == Family::Bias) return slot == 8;
        if (family == Family::Decoder) return slot == 6;
        constexpr size_t buckets[] = {16, 32, 64, 112, 208, 448};
        return slot < 6 && buckets[slot] == m && active_rows <= 438;
    }

    // These are element indices except the three explicitly named byte counts.
    constexpr size_t logical_n() const { return layout().logical_n(); }
    constexpr size_t a_bytes() const { return layout().a_bytes(); }
    constexpr size_t b_bytes() const { return layout().b_bytes(); }
    constexpr size_t c_bytes() const { return layout().c_bytes(); }
    constexpr size_t a(size_t i, size_t j) const { return layout().a(i, j); }
    constexpr size_t b(size_t i, size_t j) const { return layout().b(i, j); }
    constexpr size_t bias(size_t j) const { return layout().bias(j); }
    constexpr size_t c(size_t i, size_t j) const { return layout().c(i, j); }

private:
    // One compute column inside the two-column partition.
    constexpr bias::Layout layout() const { return {1, m, k, n}; }
};

} // namespace hm::audio::xdna2::resident
